CC = gcc
BISON  = bison
FLEX = flex
CFLAGS = -std=c11 -D_POSIX_C_SOURCE=200809L -O2 -Wall
HDRS = ast.h ast_expr.h ast_decl.h ast_stmt.h ast_phys.h ast_op.h
OBJS = main.o ast.o ast_expr.o bessel_parser.tab.o lex.yy.o
bessel: $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS)

bessel_parser.tab.c: bessel_parser.y
	$(BISON) -d -Wall bessel_parser.y

bessel_parser.tab.h: bessel_parser.tab.c

lex.yy.c: bessel_lexer.l bessel_parser.tab.h
	$(FLEX) bessel_lexer.l

main.o: main.c bessel_parser.tab.h $(HDRS)
ast.o: ast.c ast.h
ast_expr.o: ast_expr.c ast_expr.h ast.h
bessel_parser.tab.o: bessel_parser.tab.c $(HDRS)
lex.yy.o: lex.yy.c bessel_parser.tab.h ast.h

clean:
	rm -f bessel *.o bessel_parser.tab.c bessel_parser.tab.h lex.yy.c

.PHONY: clean
