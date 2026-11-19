CC = gcc
BISON  = bison
FLEX = flex

SRC = src
BUILD = build

CFLAGS = -std=c11 -D_POSIX_C_SOURCE=200809L -O2 -Wall -I$(SRC) -I$(BUILD)

HDRS = $(addprefix $(SRC)/, ast.h ast_expr.h ast_decl.h ast_stmt.h ast_phys.h ast_op.h)
SEMA_HDRS = $(SRC)/sema.h $(HDRS)
SEMA_OBJS = $(addprefix $(BUILD)/, sema.o sema_scope.o sema_stubs.o sema_types.o sema_expr.o sema_stmt.o sema_eq.o sema_physics.o)

OBJS = $(addprefix $(BUILD)/, main.o ast.o ast_expr.o const_table.o stencil.o bessel_parser.tab.o lex.yy.o) \
       $(SEMA_OBJS)

$(BUILD)/bessel: $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS) -lm

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/bessel_parser.tab.c: $(SRC)/bessel_parser.y | $(BUILD)
	$(BISON) -d -Wall -o $@ $<

$(BUILD)/bessel_parser.tab.h: $(BUILD)/bessel_parser.tab.c

$(BUILD)/lex.yy.c: $(SRC)/bessel_lexer.l $(BUILD)/bessel_parser.tab.h
	$(FLEX) -o $@ $<

$(BUILD)/%.o: $(SRC)/%.c | $(BUILD)
	$(CC) $(CFLAGS) -c -o $@ $<

$(BUILD)/%.o: $(BUILD)/%.c
	$(CC) $(CFLAGS) -c -o $@ $<

$(BUILD)/main.o: $(SRC)/main.c $(BUILD)/bessel_parser.tab.h $(SEMA_HDRS) $(SRC)/stencil.h $(SRC)/const_table.h
$(BUILD)/const_table.o: $(SRC)/const_table.c $(SRC)/const_table.h $(SEMA_HDRS)
$(BUILD)/stencil.o: $(SRC)/stencil.c $(SRC)/stencil.h $(SRC)/const_table.h $(SEMA_HDRS)
$(BUILD)/ast.o: $(SRC)/ast.c $(SRC)/ast.h
$(BUILD)/ast_expr.o: $(SRC)/ast_expr.c $(SRC)/ast_expr.h $(SRC)/ast.h
$(BUILD)/bessel_parser.tab.o: $(BUILD)/bessel_parser.tab.c $(HDRS)
$(BUILD)/lex.yy.o: $(BUILD)/lex.yy.c $(BUILD)/bessel_parser.tab.h $(SRC)/ast.h
$(BUILD)/sema_eq.o: $(SRC)/sema_eq.c $(SEMA_HDRS)
$(BUILD)/sema_physics.o: $(SRC)/sema_physics.c $(SEMA_HDRS)
$(SEMA_OBJS): $(SEMA_HDRS)

test-p2: $(BUILD)/bessel
	BIN=$(BUILD)/bessel sh tests/run_person2.sh
	$(CC) $(CFLAGS) -o $(BUILD)/test_sema_types tests/test_sema_types.c \
	    $(addprefix $(BUILD)/, ast.o ast_expr.o sema.o sema_scope.o sema_stubs.o sema_types.o sema_expr.o sema_stmt.o sema_eq.o sema_physics.o) -lm
	$(BUILD)/test_sema_types

test-p3: $(BUILD)/bessel
	BIN=$(BUILD)/bessel sh tests/run_p3.sh
	$(CC) $(CFLAGS) -o $(BUILD)/test_sema_expr tests/test_sema_expr.c \
	    $(addprefix $(BUILD)/, ast.o ast_expr.o sema.o sema_scope.o sema_stubs.o sema_types.o sema_expr.o sema_stmt.o sema_eq.o sema_physics.o) -lm
	$(BUILD)/test_sema_expr

clean:
	rm -rf $(BUILD)

.PHONY: clean test-p2 test-p3
test-p4: $(BUILD)/bessel
	BIN=$(BUILD)/bessel sh tests/run_p4.sh
	$(CC) $(CFLAGS) -o $(BUILD)/test_sema_stmt tests/test_sema_stmt.c \
	    $(addprefix $(BUILD)/, ast.o ast_expr.o sema.o sema_scope.o sema_stubs.o sema_types.o sema_expr.o sema_stmt.o sema_eq.o sema_physics.o) -lm
	$(BUILD)/test_sema_stmt

.PHONY: test-p4

test-p6: $(BUILD)/bessel
	BIN=$(BUILD)/bessel sh tests/run_p6.sh
	$(CC) $(CFLAGS) -o $(BUILD)/test_sema_eq tests/test_sema_eq.c 	    $(addprefix $(BUILD)/, ast.o ast_expr.o sema.o sema_scope.o sema_stubs.o sema_types.o sema_expr.o sema_stmt.o sema_eq.o sema_physics.o) -lm
	$(BUILD)/test_sema_eq

.PHONY: test-p6

test-p1: $(BUILD)/bessel
	BIN=$(BUILD)/bessel sh tests/test_person1.sh

.PHONY: test-p1

# Person 5: TDSE / GPE code generation, end to end against the reference
# programs (needs the MLIR build in mlir/build and LLVM_ROOT set).
test-p5:
	LLVM_ROOT=$(LLVM_ROOT) sh tests/run_p5.sh

.PHONY: test-p5

LLVM_ROOT ?= /usr/lib/llvm-17

mlir:
	CC="$(LLVM_ROOT)/bin/clang" CXX="$(LLVM_ROOT)/bin/clang++" cmake -S mlir -B mlir/build \
	    -DMLIR_DIR="$(LLVM_ROOT)/lib/cmake/mlir" -DLLVM_DIR="$(LLVM_ROOT)/lib/cmake/llvm" \
	    -DCMAKE_BUILD_TYPE=Release
	cmake --build mlir/build -j2

test-e2e:
	LLVM_ROOT=$(LLVM_ROOT) sh tests/run_e2e.sh

test-opt:
	LLVM_ROOT=$(LLVM_ROOT) sh tests/run_opt_check.sh

.PHONY: mlir test-e2e test-opt
# Spec conformance regression tests (front end; the back-end part runs when
# mlir/build/bin/bessel exists, or set DRIVER=...).
test-spec: $(BUILD)/bessel
	BIN=$(BUILD)/bessel sh tests/run_spec.sh

.PHONY: test-spec
