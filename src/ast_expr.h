/* ast_expr.h - Person 2: expression / unit node kinds and helpers. */
#ifndef BESSEL_AST_EXPR_H
#define BESSEL_AST_EXPR_H

#include "ast.h"

typedef enum {
    K_INT_LIT = NK_FIRST_FREE,
    K_REAL_LIT,
    K_BOOL_LIT,
    K_CONST,
    K_IDENT,
    K_BINOP,      /* sval = operator, kids = lhs, rhs */
    K_UNOP,       /* sval = operator, kid  = operand  */
    K_CALL,       /* sval = function name, kid = ArgList */
    K_INDEX,      /* kids = base, index */
    K_ANNOT,      /* kids = expr, Unit */
    K_ARG_LIST,
    K_INIT_LIST,
    K_UNIT,       /* kid = unit expression */
    K_UNIT_MUL,
    K_UNIT_DIV,
    K_UNIT_POW,   /* ival = integer exponent, kid = base */
    K_UNIT_NAME,  /* sval = unit name */
    K_UNIT_ONE
} ExprKind;

char *ex_strdup(const char *s);
Node *ex_binop(const char *op, int line, int col, Node *l, Node *r);
Node *ex_unop (const char *op, int line, int col, Node *operand);
Node *ex_call (char *fname /* owned */, int line, int col, Node *args);
Node *ex_set_int(Node *n, int64_t v);

#endif