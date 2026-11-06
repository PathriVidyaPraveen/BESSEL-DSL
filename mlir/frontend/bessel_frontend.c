/*
 * bessel_frontend.c
 *
 * C API that exposes the Bessel AST (src/ast*.h) to the MLIR generator
 * (MLIRGen.cpp). All AST access is read-only, NULL-safe and bounds-checked.
 *
 * Kind numbers returned here (BF_*) must stay in sync with the ExprKind /
 * StmtKind / PhysKind enums at the top of MLIRGen.cpp.
 */
#include "bessel_frontend.h"
#include "ast.h"
#include "ast_decl.h"
#include "ast_stmt.h"
#include "ast_expr.h"
#include "ast_op.h"
#include "ast_phys.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h> /* strcasecmp */

/* ------------------------------------------------------------------------ */
/* Parser / lexer hooks and globals                                          */
/* ------------------------------------------------------------------------ */

/* Defined in src/main.c for the standalone compiler. main.c is not part of
 * this library, so the library carries its own definition (the parser's
 * yyerror() reads it). */
const char *g_filename = "<input>";

extern FILE *yyin;   /* flex scanner (gen/lex.yy.c) */
int yyparse(void);   /* bison parser (gen/bessel_parser.tab.c) */

/* Opaque handle behind the BesselFrontend typedef in bessel_frontend.h.
 * If the header already defines the struct body, delete this definition. */
struct BesselFrontend {
    Node *root;
};

/* ------------------------------------------------------------------------ */
/* Kind numbers shared with MLIRGen.cpp                                      */
/* ------------------------------------------------------------------------ */

enum { BF_EXPR_INT = 0, BF_EXPR_FLOAT = 1, BF_EXPR_COMPLEX = 2,
       BF_EXPR_VAR = 3, BF_EXPR_CALL = 4, BF_EXPR_BINARY = 5,
       BF_EXPR_UNARY = 6 };
enum { BF_STMT_RETURN = 0, BF_STMT_IF = 1, BF_STMT_FOR = 2,
       BF_STMT_WHILE = 3, BF_STMT_ASSIGN = 4, BF_STMT_PHYSICS = 5 };
enum { BF_PHYS_INITIAL = 0, BF_PHYS_COORD = 1, BF_PHYS_OPERATOR = 2,
       BF_PHYS_OBSERVABLE = 3, BF_PHYS_EVOLVE = 4, BF_PHYS_EIGENSOLVE = 5 };

/*
 * AST node kind -> BF_* kind, matched on the node's label (Node.name, the
 * string passed to nd()/nd_str()/lst() in the ast_*.h constructors, e.g.
 * "FuncDef", "InitList", "Equation"). Matching is case-insensitive and several
 * aliases are listed because I have not seen the real labels for every node.
 *
 * If a node is not recognised, a one-time message is printed to stderr with
 * its real label; add that label to the table below.
 */
typedef struct { const char *label; int kind; } LabelKind;
#define LEN(a) (sizeof(a) / sizeof((a)[0]))

static const LabelKind EXPR_MAP[] = {
    {"IntLit", BF_EXPR_INT},      {"IntLiteral", BF_EXPR_INT},   {"Int", BF_EXPR_INT},
    {"Integer", BF_EXPR_INT},
    {"FloatLit", BF_EXPR_FLOAT},  {"FloatLiteral", BF_EXPR_FLOAT}, {"Float", BF_EXPR_FLOAT},
    {"RealLit", BF_EXPR_FLOAT},   {"RealLiteral", BF_EXPR_FLOAT},  {"Real", BF_EXPR_FLOAT},
    {"ComplexLit", BF_EXPR_COMPLEX}, {"ComplexLiteral", BF_EXPR_COMPLEX},
    {"Complex", BF_EXPR_COMPLEX}, {"ImagLit", BF_EXPR_COMPLEX}, {"Imag", BF_EXPR_COMPLEX},
    {"Var", BF_EXPR_VAR},         {"VarRef", BF_EXPR_VAR},       {"Ident", BF_EXPR_VAR},
    {"Id", BF_EXPR_VAR},          {"Identifier", BF_EXPR_VAR},   {"Name", BF_EXPR_VAR},
    {"Call", BF_EXPR_CALL},       {"CallExpr", BF_EXPR_CALL},    {"FuncCall", BF_EXPR_CALL},
    {"Binary", BF_EXPR_BINARY},   {"BinOp", BF_EXPR_BINARY},     {"BinaryOp", BF_EXPR_BINARY},
    {"BinExpr", BF_EXPR_BINARY},  {"BinaryExpr", BF_EXPR_BINARY},
    {"UnOp", BF_EXPR_UNARY},      {"Unary", BF_EXPR_UNARY},      {"UnaryOp", BF_EXPR_UNARY},
    {"UnExpr", BF_EXPR_UNARY},    {"UnaryExpr", BF_EXPR_UNARY},
};

static const LabelKind STMT_MAP[] = {
    {"Return", BF_STMT_RETURN}, {"ReturnStmt", BF_STMT_RETURN},
    {"If", BF_STMT_IF},         {"IfStmt", BF_STMT_IF},
    {"For", BF_STMT_FOR},       {"ForStmt", BF_STMT_FOR},
    {"While", BF_STMT_WHILE},   {"WhileStmt", BF_STMT_WHILE},
    {"Assign", BF_STMT_ASSIGN}, {"AssignStmt", BF_STMT_ASSIGN}, {"Assignment", BF_STMT_ASSIGN},
};

/* Physics declarations/statements. Any label here also makes the node a
 * BF_STMT_PHYSICS statement. */
static const LabelKind PHYS_MAP[] = {
    {"Initial", BF_PHYS_INITIAL},       {"InitialCondition", BF_PHYS_INITIAL},
    {"Init", BF_PHYS_INITIAL},
    {"Coord", BF_PHYS_COORD},           {"Coords", BF_PHYS_COORD},
    {"Coordinates", BF_PHYS_COORD},
    {"Operator", BF_PHYS_OPERATOR},     {"Op", BF_PHYS_OPERATOR},
    {"Observable", BF_PHYS_OBSERVABLE},
    {"Evolve", BF_PHYS_EVOLVE},         {"EvolveStmt", BF_PHYS_EVOLVE},
    {"Eigensolve", BF_PHYS_EIGENSOLVE}, {"EigenSolve", BF_PHYS_EIGENSOLVE},
    {"Eigen", BF_PHYS_EIGENSOLVE},
};

/* ------------------------------------------------------------------------ */
/* Small safe-access helpers                                                 */
/* ------------------------------------------------------------------------ */

/* All accessors are read-only, so the handle is treated as const Node. */
static const Node *CN(const void *p) { return (const Node *)p; }

/* i-th child, or NULL if the node / child does not exist. */
static const Node *kid(const Node *n, size_t i) {
    return (n && n->kids && i < (size_t)n->nkids) ? n->kids[i] : NULL;
}
static size_t nkids(const Node *n) { return (n && n->nkids > 0) ? (size_t)n->nkids : 0; }

/*
 * Identifier text of a node. The constructors store the node's LABEL in
 * Node.name and the payload string (identifier, operator, class name) in
 * Node.sval, e.g. nd_str(K_FUNC_DEF, "FuncDef", line, col, name). So prefer
 * sval and fall back to name.
 */
static const char *ident(const Node *n) {
    if (!n) return NULL;
    return n->sval ? n->sval : n->name;
}

static double num_of(const Node *n) {
    if (!n) return 0.0;
    if (n->has_fval) return n->fval;
    if (n->has_ival) return (double)n->ival;
    return 0.0;
}

static int lookup(const Node *n, const LabelKind *tbl, size_t cnt) {
    if (!n || !n->name) return -1;
    for (size_t i = 0; i < cnt; i++)
        if (!strcasecmp(n->name, tbl[i].label)) return tbl[i].kind;
    return -1;
}

static void warn_unmapped(const Node *n, const char *what) {
    static const char *seen[64];
    static int nseen = 0;
    if (!n) return;
    const char *label = n->name ? n->name : "(null)";
    for (int i = 0; i < nseen; i++)
        if (!strcmp(seen[i], label)) return;
    if (nseen < 64) seen[nseen++] = label;
    fprintf(stderr,
            "bessel_frontend: no %s mapping for node kind=%d label=\"%s\" (line %d)\n",
            what, n->kind, label, n->line);
}

static int type_kind(const Node *t) {
    const char *s = ident(t);
    if (!s) return 1;
    if (!strcmp(s, "int") || !strcmp(s, "integer")) return 0;
    if (!strcmp(s, "complex")) return 2;
    if (!strcmp(s, "bool") || !strcmp(s, "boolean")) return 3;
    return 1; /* real / float / double */
}

static const Node *root_of(const BesselFrontend *fe) {
    return fe && fe->root ? fe->root : ast_root;
}

/* ------------------------------------------------------------------------ */
/* Open / print / close                                                      */
/* ------------------------------------------------------------------------ */

/* status: 0 = ok, 1 = cannot open file, 2 = parse error, 3 = out of memory. */
BesselFrontend *bessel_frontend_open(const char *path, int *status) {
    if (status) *status = 0;

    FILE *f = fopen(path, "r");
    if (!f) {
        perror(path);
        if (status) *status = 1;
        return NULL;
    }

    g_filename = path;
    ast_root = NULL;
    yyin = f;
    int rc = yyparse();
    fclose(f);
    yyin = NULL;

    if (rc != 0 || !ast_root) {
        fprintf(stderr, "%s: parse failed; no AST produced\n", path);
        if (status) *status = 2;
        return NULL;
    }

    /* TODO: run semantic analysis here, as src/main.c does (sema_create(...)). */

    BesselFrontend *fe = (BesselFrontend *)calloc(1, sizeof *fe);
    if (!fe) {
        if (status) *status = 3;
        return NULL;
    }
    fe->root = ast_root;
    return fe;
}

void bessel_frontend_print_stencil(const BesselFrontend *fe, FILE *out) {
    /* Placeholder smoke-test dump: print the AST. */
    const Node *root = root_of(fe);
    if (!root) { fprintf(out, "(empty)\n"); return; }
    node_print(root, out);
}

void bessel_frontend_close(BesselFrontend *fe) {
    node_free(ast_root);
    ast_root = NULL;
    free(fe);
}

/* ------------------------------------------------------------------------ */
/* Module / functions                                                        */
/* ------------------------------------------------------------------------ */

size_t bessel_module_num_functions(const BesselFrontend *fe) {
    const Node *root = root_of(fe);
    size_t c = 0;
    for (size_t i = 0; i < nkids(root); i++) {
        const Node *k = kid(root, i);
        if (k && k->kind == K_FUNC_DEF) c++;
    }
    return c;
}

const void *bessel_module_function_at(const BesselFrontend *fe, size_t idx) {
    const Node *root = root_of(fe);
    size_t c = 0;
    for (size_t i = 0; i < nkids(root); i++) {
        const Node *k = kid(root, i);
        if (k && k->kind == K_FUNC_DEF) {
            if (c == idx) return k;
            c++;
        }
    }
    return NULL;
}

/* FuncDef layout (assumed): kids[0] = return type, kids[1] = param list,
 * kids[2] = body block; sval = function name. */
const char *bessel_function_name(const void *fn) { return ident(CN(fn)); }
int bessel_function_return_kind(const void *fn) { return type_kind(kid(CN(fn), 0)); }
size_t bessel_function_num_params(const void *fn) { return nkids(kid(CN(fn), 1)); }

const char *bessel_function_param_name(const void *fn, size_t i) {
    return ident(kid(kid(CN(fn), 1), i));
}
int bessel_function_param_kind(const void *fn, size_t i) {
    return type_kind(kid(kid(kid(CN(fn), 1), i), 0));
}
const void *bessel_function_body(const void *fn) { return kid(CN(fn), 2); }

/* ------------------------------------------------------------------------ */
/* Statements                                                                */
/* ------------------------------------------------------------------------ */

size_t bessel_block_num_stmts(const void *block) { return nkids(CN(block)); }
const void *bessel_block_stmt_at(const void *block, size_t i) { return kid(CN(block), i); }

int bessel_stmt_kind(const void *stmt) {
    const Node *n = CN(stmt);
    int k = lookup(n, STMT_MAP, LEN(STMT_MAP));
    if (k >= 0) return k;
    if (lookup(n, PHYS_MAP, LEN(PHYS_MAP)) >= 0) return BF_STMT_PHYSICS;
    warn_unmapped(n, "statement");
    return -1; /* MLIRGen skips unknown statements */
}

int bessel_return_has_expr(const void *s) { return kid(CN(s), 0) != NULL; }
const void *bessel_return_expr(const void *s) { return kid(CN(s), 0); }

const void *bessel_if_cond(const void *s) { return kid(CN(s), 0); }
const void *bessel_if_then(const void *s) { return kid(CN(s), 1); }
int bessel_if_has_else(const void *s) { return kid(CN(s), 2) != NULL; }
const void *bessel_if_else(const void *s) { return kid(CN(s), 2); }

const void *bessel_for_lower(const void *s) { return kid(CN(s), 0); }
const void *bessel_for_upper(const void *s) { return kid(CN(s), 1); }
const void *bessel_for_step(const void *s)  { return kid(CN(s), 2); }
const void *bessel_for_body(const void *s)  { return kid(CN(s), 3); }
/* Induction variable: assumed to be the payload string of the For node.
 * Returns NULL if there is none (MLIRGen then does not bind a loop variable). */
const char *bessel_for_ivar(const void *s) { const Node *n = CN(s); return n ? n->sval : NULL; }

const void *bessel_while_cond(const void *s) { return kid(CN(s), 0); }
const void *bessel_while_body(const void *s) { return kid(CN(s), 1); }

const char *bessel_assign_name(const void *s) { return ident(kid(CN(s), 0)); }
const void *bessel_assign_rhs(const void *s) { return kid(CN(s), 1); }

/* ------------------------------------------------------------------------ */
/* Expressions                                                               */
/* ------------------------------------------------------------------------ */

int bessel_expr_kind(const void *e) {
    const Node *n = CN(e);
    int k = lookup(n, EXPR_MAP, LEN(EXPR_MAP));
    if (k >= 0) return k;
    /* Fallbacks for literals whose label is not in the table. */
    if (n && n->has_ival) return BF_EXPR_INT;
    if (n && n->has_fval) return BF_EXPR_FLOAT;
    warn_unmapped(n, "expression");
    return -1;
}

int64_t bessel_expr_int(const void *e)   { const Node *n = CN(e); return n ? n->ival : 0; }
double  bessel_expr_float(const void *e) { return num_of(CN(e)); }

/* Complex literal: two numeric children (re, im) if present; otherwise treated
 * as a pure-imaginary literal whose value is stored on the node itself.
 * Verify against how the parser builds complex literals. */
double bessel_expr_complex_re(const void *e) {
    const Node *n = CN(e);
    return nkids(n) >= 2 ? num_of(kid(n, 0)) : 0.0;
}
double bessel_expr_complex_im(const void *e) {
    const Node *n = CN(e);
    return nkids(n) >= 2 ? num_of(kid(n, 1)) : num_of(n);
}

const char *bessel_expr_var(const void *e) { return ident(CN(e)); }

/* Call layout (assumed): sval = callee name, kids[0] = argument list. */
const char *bessel_expr_call_name(const void *e) { return ident(CN(e)); }
size_t bessel_expr_call_num_args(const void *e) { return nkids(kid(CN(e), 0)); }
const void *bessel_expr_call_arg(const void *e, size_t i) { return kid(kid(CN(e), 0), i); }

/* Binary layout (assumed): sval = operator text, kids[0] = lhs, kids[1] = rhs.
 * 0 + 1 - 2 * 3 / 4 ^ 5 %  |  6 <  7 <=  8 >  9 >=  10 ==  11 !=  |  12 &&  13 ||
 * Returns -1 for anything else (an unknown-operator message is printed). */
int bessel_expr_binop(const void *e) {
    const Node *n = CN(e);
    const char *op = n ? n->sval : NULL;
    if (!op) {
        fprintf(stderr,
                "bessel_frontend: binary node has no operator text "
                "(kind=%d label=\"%s\" nkids=%d has_ival=%d ival=%lld line=%d)\n",
                n ? n->kind : -1, (n && n->name) ? n->name : "(null)",
                n ? n->nkids : 0, n ? n->has_ival : 0,
                n ? (long long)n->ival : 0LL, n ? n->line : 0);
        return -1;
    }
    if (!strcmp(op, "+")) return 0;
    if (!strcmp(op, "-")) return 1;
    if (!strcmp(op, "*")) return 2;
    if (!strcmp(op, "/")) return 3;
    if (!strcmp(op, "^") || !strcmp(op, "**")) return 4;
    if (!strcmp(op, "%")) return 5;
    if (!strcmp(op, "<")) return 6;
    if (!strcmp(op, "<=")) return 7;
    if (!strcmp(op, ">")) return 8;
    if (!strcmp(op, ">=")) return 9;
    if (!strcmp(op, "==")) return 10;
    if (!strcmp(op, "!=")) return 11;
    if (!strcmp(op, "&&") || !strcmp(op, "and")) return 12;
    if (!strcmp(op, "||") || !strcmp(op, "or")) return 13;
    fprintf(stderr, "bessel_frontend: unknown binary operator \"%s\"\n", op);
    return -1;
}
const void *bessel_expr_lhs(const void *e) { return kid(CN(e), 0); }
const void *bessel_expr_rhs(const void *e) { return kid(CN(e), 1); }

/* Unary layout (assumed): sval = operator text, kids[0] = operand.
 * Returns 0 = negate, 1 = unary plus, 2 = logical not, 3 = unsupported. */
int bessel_expr_unop(const void *e) {
    const Node *n = CN(e);
    const char *op = n ? n->sval : NULL;
    if (!op) return 3;
    if (!strcmp(op, "-")) return 0;
    if (!strcmp(op, "+")) return 1;
    if (!strcmp(op, "!") || !strcmp(op, "not") || !strcmp(op, "~")) return 2;
    return 3;
}
const void *bessel_expr_operand(const void *e) { return kid(CN(e), 0); }

/* ------------------------------------------------------------------------ */
/* Physics                                                                   */
/* ------------------------------------------------------------------------ */

int bessel_phys_kind(const void *d) {
    const Node *n = CN(d);
    int k = lookup(n, PHYS_MAP, LEN(PHYS_MAP));
    if (k < 0) warn_unmapped(n, "physics");
    return k;
}
const char *bessel_phys_name(const void *d) { return ident(CN(d)); }
const void *bessel_phys_expr(const void *d) { return kid(CN(d), 1); }

int bessel_phys_is_list(const void *d) {
    const Node *rhs = kid(CN(d), 1);
    return rhs && rhs->kind == K_INIT_LIST;
}
size_t bessel_phys_num_list_items(const void *d) {
    const Node *rhs = kid(CN(d), 1);
    return (rhs && rhs->kind == K_INIT_LIST) ? nkids(rhs) : 0;
}
const void *bessel_phys_list_item(const void *d, size_t i) {
    return kid(kid(CN(d), 1), i);
}

int bessel_phys_elem_kind(const void *d) { (void)d; return 1; } /* real */
int64_t bessel_phys_arity(const void *d) {
    const Node *rhs = kid(CN(d), 1);
    size_t items = (rhs && rhs->kind == K_INIT_LIST) ? nkids(rhs) : 1;
    return items > 0 ? (int64_t)items : 1;
}
int64_t bessel_phys_rank(const void *d) {
    size_t r = nkids(kid(CN(d), 0));
    return r > 0 ? (int64_t)r : 1;
}

/* Caller must free() the returned array. TODO: real extents from the domain. */
int64_t *bessel_phys_shape(const void *d) {
    int64_t rank = bessel_phys_rank(d);
    int64_t *shape = (int64_t *)malloc(sizeof(int64_t) * (size_t)rank);
    if (!shape) return NULL;
    for (int64_t i = 0; i < rank; i++) shape[i] = 1;
    return shape;
}

const char *bessel_phys_coord_name(const void *d, size_t axis) {
    return ident(kid(kid(CN(d), 0), axis));
}

/* Equation class if the node carries one (K_EQ_DECL stores it in sval). */
const char *bessel_phys_equation(const void *d) {
    const Node *n = CN(d);
    return (n && n->sval) ? n->sval : "TDSE";
}
double bessel_phys_from(const void *d) { return num_of(kid(CN(d), 0)); }
double bessel_phys_to(const void *d)   { return num_of(kid(CN(d), 1)); }
double bessel_phys_step(const void *d) { return num_of(kid(CN(d), 2)); }

/* The original had identical branches for K_EQ_DECL and everything else;
 * kept as kids[0]. Confirm which child holds the operator expression. */
const void *bessel_phys_op_expr(const void *d) { return kid(CN(d), 0); }
const char *bessel_phys_eigen_name(const void *d) { return ident(CN(d)); }
const char *bessel_phys_eigenvalue_name(const void *d) { (void)d; return "eigenvalue"; }