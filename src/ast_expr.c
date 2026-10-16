/* ast_expr.c - helpers for expression / unit nodes. */
#include <stdlib.h>
#include <string.h>
#include "ast_expr.h"

char *ex_strdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = malloc(n);
    if (!p) { fprintf(stderr, "out of memory\n"); exit(2); }
    memcpy(p, s, n);
    return p;
}

Node *ex_binop(const char *op, int line, int col, Node *l, Node *r) {
    Node *n = nd2(K_BINOP, "BinOp", line, col, l, r);
    n->sval = ex_strdup(op);
    return n;
}

Node *ex_unop(const char *op, int line, int col, Node *operand) {
    Node *n = nd1(K_UNOP, "UnOp", line, col, operand);
    n->sval = ex_strdup(op);
    return n;
}

Node *ex_call(char *fname, int line, int col, Node *args) {
    Node *n = nd1(K_CALL, "Call", line, col, args);
    n->sval = fname;
    return n;
}

Node *ex_set_int(Node *n, int64_t v) {
    n->ival = v; n->has_ival = 1;
    return n;
}