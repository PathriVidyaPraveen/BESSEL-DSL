/*
 * bessel_frontend.c
 *
 * C API that exposes the Bessel AST (src/ast*.h), the semantic-analysis
 * record (sema.h) and StencilIR (stencil.h) to the MLIR generator
 * (MLIRGen.cpp). All AST access is read-only, NULL-safe and bounds-checked.
 *
 * Kind numbers returned here (BF_*) must stay in sync with the ExprKind /
 * StmtKind enums at the top of MLIRGen.cpp.
 */
#include "bessel_frontend.h"
#include "ast.h"
#include "ast_decl.h"
#include "ast_stmt.h"
#include "ast_expr.h"
#include "ast_op.h"
#include "ast_phys.h"
#include "sema.h"
#include "stencil.h"

#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------ */
/* Parser / lexer hooks and globals                                          */
/* ------------------------------------------------------------------------ */

/* Defined in src/main.c for the standalone compiler. main.c is not part of
 * this library, so the library carries its own definition (the parser's
 * yyerror() reads it). */
const char *g_filename = "<input>";

extern FILE *yyin;   /* flex scanner (gen/lex.yy.c) */
extern int error_count; /* lexer + parser error counter (bessel_lexer.l) */
int yyparse(void);   /* bison parser (gen/bessel_parser.tab.c) */

typedef struct {
    char  *name;
    int    kind;    /* 0 = int, 1 = real, 2 = complex, 3 = bool */
    double value;
    double im;      /* imaginary part of a complex global */
} GlobalConst;

/* Opaque handle behind the BesselFrontend typedef in bessel_frontend.h. */
struct BesselFrontend {
    Node             *root;
    SemaCtx          *sema;      /* owns the SemProgram */
    const SemProgram *prog;
    StencilIR        *ir;
    GlobalConst      *globals;
    size_t            nglobals;
    const Node      **garrays;   /* global array declarations */
    size_t            ngarrays;
};

/* Needed by bessel_expr_annot_scale(), which only receives an expression. */
static SemaCtx *g_sema = NULL;
/* Needed by bessel_const_eval() (constant globals). */
static const BesselFrontend *g_fe = NULL;

/* ------------------------------------------------------------------------ */
/* Kind numbers shared with MLIRGen.cpp                                      */
/* ------------------------------------------------------------------------ */

enum { BF_EXPR_INT = 0, BF_EXPR_FLOAT = 1, BF_EXPR_COMPLEX = 2,
       BF_EXPR_VAR = 3, BF_EXPR_CALL = 4, BF_EXPR_BINARY = 5,
       BF_EXPR_UNARY = 6, BF_EXPR_ANNOT = 7, BF_EXPR_BOOL = 8,
       BF_EXPR_INDEX = 9, BF_EXPR_INITLIST = 10 };
enum { BF_STMT_RETURN = 0, BF_STMT_IF = 1, BF_STMT_FOR = 2,
       BF_STMT_WHILE = 3, BF_STMT_ASSIGN = 4, BF_STMT_DECL = 5,
       BF_STMT_BLOCK = 6, BF_STMT_DOWHILE = 7 };

/* ------------------------------------------------------------------------ */
/* Small safe-access helpers                                                 */
/* ------------------------------------------------------------------------ */

static const Node *CN(const void *p) { return (const Node *)p; }
/* sema's evaluators take Node * but do not modify the tree */
static Node *MN(const Node *n) { return (Node *)(uintptr_t)n; }

/* i-th child, or NULL if the node / child does not exist. */
static const Node *kid(const Node *n, size_t i) {
    return (n && n->kids && i < (size_t)n->nkids) ? n->kids[i] : NULL;
}
static size_t nkids(const Node *n) { return (n && n->nkids > 0) ? (size_t)n->nkids : 0; }

/* Optional parts are stored as K_EMPTY nodes (see ast_decl.h): treat as absent. */
static const Node *present(const Node *n) {
    return (n && n->kind != K_EMPTY) ? n : NULL;
}

/* Identifier text: the payload string (sval), falling back to the label. */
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

static void warn_unmapped(const Node *n, const char *what) {
    static int seen[64];
    static int nseen = 0;
    if (!n) return;
    for (int i = 0; i < nseen; i++)
        if (seen[i] == n->kind) return;
    if (nseen < 64) seen[nseen++] = n->kind;
    fprintf(stderr,
            "bessel_frontend: no %s mapping for node kind=%d label=\"%s\" (line %d)\n",
            what, n->kind, n->name ? n->name : "(null)", n->line);
}

/* "int" 0, "real" 1, "complex" 2, "bool" 3. Unknown / missing -> real. */
static int scalar_str_kind(const char *s) {
    if (!s) return 1;
    if (!strcmp(s, "int") || !strcmp(s, "integer")) return 0;
    if (!strcmp(s, "complex")) return 2;
    if (!strcmp(s, "bool") || !strcmp(s, "boolean")) return 3;
    return 1;
}
static int type_kind(const Node *t) { return scalar_str_kind(ident(t)); }

static const Node *root_of(const BesselFrontend *fe) {
    return fe && fe->root ? fe->root : ast_root;
}

/* ------------------------------------------------------------------------ */
/* Global constants                                                          */
/* ------------------------------------------------------------------------ */

static int simple_eval(const BesselFrontend *fe, const Node *n, double complex *out);

static int global_lookup(const BesselFrontend *fe, const char *name, double complex *out) {
    if (!strcmp(name, "i")) { *out = I; return 1; }           /* imaginary unit */
    for (size_t i = 0; fe && i < fe->nglobals; i++)
        if (!strcmp(fe->globals[i].name, name)) {
            *out = fe->globals[i].value + I * fe->globals[i].im;
            return 1;
        }
    return 0;
}

static int is_int_expr(const Node *n) {
    if (!n) return 0;
    if (n->kind == K_INT_LIT) return 1;
    Type *t = g_sema ? sema_get_type(g_sema, n) : NULL;
    return t && t->kind == TY_VALUE && t->scalar == SC_INT;
}

/* Literal / arithmetic evaluator over earlier globals (complex-valued, so
 * `1 + 2 * i` is a constant). Silent on failure. */
static int simple_eval(const BesselFrontend *fe, const Node *n, double complex *out) {
    if (!n) return 0;
    switch (n->kind) {
    case K_INT_LIT:
    case K_REAL_LIT:
        *out = num_of(n);
        return 1;
    case K_BOOL_LIT:
        *out = n->ival ? 1.0 : 0.0;
        return 1;
    case K_IDENT:
        return n->sval ? global_lookup(fe, n->sval, out) : 0;
    case K_CONST: {
        double v = 0.0;
        Dim dim;
        if (!n->sval || !sema_const_info(n->sval, &v, &dim)) return 0;
        *out = v;
        return 1;
    }
    case K_ANNOT: {
        double scale = 1.0;
        Dim dim;
        if (!simple_eval(fe, kid(n, 0), out)) return 0;
        /* spec 2.1.5: on a built-in constant `@` only asserts the dimension */
        if (kid(n, 0) && kid(n, 0)->kind == K_CONST) return 1;
        if (g_sema && kid(n, 1) && sema_eval_unit(g_sema, kid(n, 1), &scale, &dim)) *out *= scale;
        return 1;
    }
    case K_UNOP: {
        double complex a;
        if (!n->sval || !simple_eval(fe, kid(n, 0), &a)) return 0;
        if (!strcmp(n->sval, "-")) { *out = -a; return 1; }
        if (!strcmp(n->sval, "+")) { *out = a;  return 1; }
        return 0;
    }
    case K_BINOP: {
        double complex a, b;
        if (!n->sval || !simple_eval(fe, kid(n, 0), &a) || !simple_eval(fe, kid(n, 1), &b))
            return 0;
        if (!strcmp(n->sval, "+")) { *out = a + b; return 1; }
        if (!strcmp(n->sval, "-")) { *out = a - b; return 1; }
        if (!strcmp(n->sval, "*")) { *out = a * b; return 1; }
        if (!strcmp(n->sval, "/")) {
            if (is_int_expr(kid(n, 0)) && is_int_expr(kid(n, 1)) && creal(b) != 0.0)
                *out = (double)((long long)creal(a) / (long long)creal(b)); /* int / int */
            else
                *out = a / b;
            return 1;
        }
        if (!strcmp(n->sval, "^") || !strcmp(n->sval, "**")) {
            *out = (cimag(a) == 0.0 && cimag(b) == 0.0) ? pow(creal(a), creal(b)) : cpow(a, b);
            return 1;
        }
        return 0;
    }
    default:
        return 0;
    }
}

/* Collect top-level scalar declarations with a constant initializer
 * (`real x = <const>;`, `complex c = 1 + 2 * i;`, ...) and global arrays. */
static void collect_globals(BesselFrontend *fe) {
    const Node *root = root_of(fe);
    size_t cap = 0, acap = 0;
    for (size_t i = 0; i < nkids(root); i++) {
        const Node *d = kid(root, i);
        if (!d || d->kind != K_VAR_DECL || !d->sval) continue;
        if (nkids(kid(d, 1)) > 0) {                       /* array */
            if (fe->ngarrays == acap) {
                acap = acap ? acap * 2 : 4;
                const Node **a = (const Node **)realloc((void *)fe->garrays, acap * sizeof *a);
                if (!a) return;
                fe->garrays = a;
            }
            fe->garrays[fe->ngarrays++] = d;
            continue;
        }
        const Node *init = present(kid(d, 2));
        if (!init) continue;
        int tk = type_kind(kid(d, 0));

        double complex z = 0.0;
        double v = 0.0;
        int ok = simple_eval(fe, init, &z);
        v = creal(z);
        if (!ok && fe->sema) {                            /* built-in functions, ... */
            Dim dim;
            ok = sema_const_real(fe->sema, MN(init), &v, &dim);
            z = v;
        }
        if (!ok) {
            fprintf(stderr,
                    "bessel_frontend: global '%s' (line %d) is not a compile-time "
                    "constant; it will not be visible inside functions\n",
                    d->sval, d->line);
            continue;
        }
        if (fe->nglobals == cap) {
            cap = cap ? cap * 2 : 8;
            GlobalConst *g = (GlobalConst *)realloc(fe->globals, cap * sizeof *g);
            if (!g) return;
            fe->globals = g;
        }
        fe->globals[fe->nglobals].name  = strdup(d->sval);
        fe->globals[fe->nglobals].kind  = tk;
        fe->globals[fe->nglobals].value = v;
        fe->globals[fe->nglobals].im    = tk == 2 ? cimag(z) : 0.0;
        fe->nglobals++;
    }
}

size_t bessel_num_globals(const BesselFrontend *fe) { return fe ? fe->nglobals : 0; }
const char *bessel_global_name(const BesselFrontend *fe, size_t i) {
    return (fe && i < fe->nglobals) ? fe->globals[i].name : NULL;
}
int bessel_global_kind(const BesselFrontend *fe, size_t i) {
    return (fe && i < fe->nglobals) ? fe->globals[i].kind : 1;
}
double bessel_global_value(const BesselFrontend *fe, size_t i) {
    return (fe && i < fe->nglobals) ? fe->globals[i].value : 0.0;
}
double bessel_global_value_im(const BesselFrontend *fe, size_t i) {
    return (fe && i < fe->nglobals) ? fe->globals[i].im : 0.0;
}
size_t bessel_num_global_arrays(const BesselFrontend *fe) { return fe ? fe->ngarrays : 0; }
const void *bessel_global_array_at(const BesselFrontend *fe, size_t i) {
    return (fe && i < fe->ngarrays) ? (const void *)fe->garrays[i] : NULL;
}

/* ------------------------------------------------------------------------ */
/* Open / print / close                                                      */
/* ------------------------------------------------------------------------ */

static void fe_destroy(BesselFrontend *fe) {
    if (fe) {
        for (size_t i = 0; i < fe->nglobals; i++) free(fe->globals[i].name);
        free(fe->globals);
        free((void *)fe->garrays);
        if (fe->ir) stencil_ir_free(fe->ir);      /* before sema: it points into it */
        if (fe->sema) sema_destroy(fe->sema);
    }
    node_free(ast_root);
    ast_root = NULL;
    error_count = 0; 
    g_sema = NULL;
    g_fe = NULL;
    free(fe);
}

/* ------------------------------------------------------------------------ */
/* Open / print / close                                                      */
/* ------------------------------------------------------------------------ */

/* status: 0 = ok, 1 = cannot open file or lexical / syntax error,
 * 3 = semantic error, 4 = out of memory. */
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
    error_count = 0; 
    yyin = f;
    int rc = yyparse();
    fclose(f);
    yyin = NULL;

    if (rc != 0 || error_count > 0 || !ast_root) {
        fprintf(stderr, "%s: parse failed; no AST produced\n", path);
        if (status) *status = 1;
        return NULL;
    }

    BesselFrontend *fe = (BesselFrontend *)calloc(1, sizeof *fe);
    if (!fe) {
        if (status) *status = 4;
        return NULL;
    }
    fe->root = ast_root;

    /* Semantic analysis, as src/main.c does. */
    fe->sema = sema_create(ast_root, path);
    if (!fe->sema) {
        if (status) *status = 4;
        fe_destroy(fe);
        return NULL;
    }
    g_sema = fe->sema;
    sema_run(fe->sema);
    if (fe->sema->errors > 0) {
        if (status) *status = 3;     /* messages were printed by sema */
        fe_destroy(fe);
        return NULL;
    }

    fe->prog = sema_program(fe->sema);
    if (fe->prog) fe->ir = stencil_ir_build(fe->sema, fe->prog);

    g_fe = fe;
    collect_globals(fe);
    return fe;
}

void bessel_frontend_print_stencil(const BesselFrontend *fe, FILE *out) {
    if (fe && fe->ir) { stencil_ir_print(fe->ir, out); return; }
    const Node *root = root_of(fe);
    if (!root) { fprintf(out, "(empty)\n"); return; }
    node_print(root, out);
}

void bessel_frontend_close(BesselFrontend *fe) { fe_destroy(fe); }

/* ------------------------------------------------------------------------ */
/* Module: functions and top-level items                                     */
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

size_t bessel_module_num_items(const BesselFrontend *fe) { return nkids(root_of(fe)); }
const void *bessel_module_item_at(const BesselFrontend *fe, size_t i) { return kid(root_of(fe), i); }

int bessel_item_kind(const void *item) {
    const Node *n = CN(item);
    if (!n) return BESSEL_ITEM_OTHER;
    switch (n->kind) {
    case K_DOMAIN:     return BESSEL_ITEM_DOMAIN;
    case K_FIELD:      return BESSEL_ITEM_FIELD;
    case K_INITIAL:    return BESSEL_ITEM_INITIAL;
    case K_OPERATOR:   return BESSEL_ITEM_OPERATOR;
    case K_OBSERVABLE: return BESSEL_ITEM_OBSERVABLE;
    case K_EQ_DECL:    return BESSEL_ITEM_EQUATION;
    case K_BOUNDARY:   return BESSEL_ITEM_BOUNDARY;
    case K_EVOLVE:     return BESSEL_ITEM_EVOLVE;
    default:           return BESSEL_ITEM_OTHER;
    }
}

/* ------------------------------------------------------------------------ */
/* Whole-program data (semantic analysis / StencilIR)                        */
/* ------------------------------------------------------------------------ */

static const StencilAxis *axis_at(const BesselFrontend *fe, size_t i) {
    if (!fe || !fe->ir || !fe->ir->axes || i >= (size_t)fe->ir->n_axes) return NULL;
    return &fe->ir->axes[i];
}

size_t bessel_num_axes(const BesselFrontend *fe) {
    return (fe && fe->ir && fe->ir->n_axes > 0) ? (size_t)fe->ir->n_axes : 0;
}
const char *bessel_axis_name(const BesselFrontend *fe, size_t i) {
    const StencilAxis *a = axis_at(fe, i); return a ? a->name : NULL;
}
double bessel_axis_lo(const BesselFrontend *fe, size_t i) {
    const StencilAxis *a = axis_at(fe, i); return a ? a->lo : 0.0;
}
double bessel_axis_step(const BesselFrontend *fe, size_t i) {
    const StencilAxis *a = axis_at(fe, i); return a ? a->step : 1.0;
}
int64_t bessel_axis_points(const BesselFrontend *fe, size_t i) {
    const StencilAxis *a = axis_at(fe, i); return a ? (int64_t)a->N : 1;
}
int bessel_axis_periodic(const BesselFrontend *fe, size_t i) {
    const StencilAxis *a = axis_at(fe, i); return a ? a->is_periodic : 0;
}
double bessel_hbar(const BesselFrontend *fe) {
    return (fe && fe->prog) ? fe->prog->hbar : 1.0;
}
double bessel_time_hbar(const BesselFrontend *fe) {
    return (fe && fe->prog && fe->prog->time_hbar > 0.0) ? fe->prog->time_hbar : bessel_hbar(fe);
}
int bessel_observable_is_field(const BesselFrontend *fe, const char *name) {
    if (!fe || !fe->prog || !name) return -1;
    for (int i = 0; i < fe->prog->n_observables; i++)
        if (fe->prog->observables[i].name && !strcmp(fe->prog->observables[i].name, name))
            return fe->prog->observables[i].is_field ? 1 : 0;
    return -1;
}
double bessel_cell_volume(const BesselFrontend *fe) {
    double v = 1.0;
    for (size_t i = 0; i < bessel_num_axes(fe); i++) v *= bessel_axis_step(fe, i);
    return v;
}

static const SemField *find_field(const BesselFrontend *fe, const char *name) {
    if (!fe || !fe->prog || !name) return NULL;
    for (int i = 0; i < fe->prog->n_fields; i++)
        if (fe->prog->fields[i].name && !strcmp(fe->prog->fields[i].name, name))
            return &fe->prog->fields[i];
    return NULL;
}
int bessel_field_scalar_kind(const BesselFrontend *fe, const char *name) {
    const SemField *f = find_field(fe, name);
    return (f && f->scalar) ? scalar_str_kind(f->scalar) : -1;
}
int bessel_field_arity(const BesselFrontend *fe, const char *name) {
    const SemField *f = find_field(fe, name);
    return f ? (f->arity > 0 ? f->arity : 1) : -1;
}
const char *bessel_governed_field(const BesselFrontend *fe) {
    if (fe && fe->ir && fe->ir->governed) return fe->ir->governed;
    if (fe && fe->prog && fe->prog->governed) return fe->prog->governed;
    return NULL;
}
const char *bessel_equation_class(const BesselFrontend *fe) {
    if (fe && fe->ir && fe->ir->eq_class) return fe->ir->eq_class;
    if (fe && fe->prog && fe->prog->eq_class) return fe->prog->eq_class;
    return NULL;
}

int bessel_boundary_kind(const BesselFrontend *fe) {
    return (fe && fe->ir) ? (int)fe->ir->boundary.kind : 0;   /* SEM_BND_* = 0..3 */
}
const char *bessel_boundary_field(const BesselFrontend *fe) {
    return (fe && fe->ir) ? fe->ir->boundary.field : NULL;
}
double bessel_boundary_value(const BesselFrontend *fe)    { return (fe && fe->ir) ? fe->ir->boundary.dirichlet_val : 0.0; }
double bessel_boundary_width(const BesselFrontend *fe)    { return (fe && fe->ir) ? fe->ir->boundary.absorb_width : 0.0; }
double bessel_boundary_strength(const BesselFrontend *fe) { return (fe && fe->ir) ? fe->ir->boundary.absorb_strength : 0.0; }

int bessel_has_time(const BesselFrontend *fe)  { return (fe && fe->ir) ? fe->ir->has_time : 0; }
double bessel_time_t0(const BesselFrontend *fe) { return (fe && fe->ir) ? fe->ir->t0 : 0.0; }
double bessel_time_t1(const BesselFrontend *fe) { return (fe && fe->ir) ? fe->ir->t1 : 0.0; }
double bessel_time_dt(const BesselFrontend *fe) { return (fe && fe->ir) ? fe->ir->dt : 0.0; }
long bessel_time_nsteps(const BesselFrontend *fe) { return (fe && fe->prog) ? fe->prog->nsteps : 0; }

/* Equation terms (sema record, spec 6.4) */
static const SemTerm *term_at(const BesselFrontend *fe, size_t i) {
    if (!fe || !fe->prog || !fe->prog->terms || i >= (size_t)fe->prog->n_terms) return NULL;
    return &fe->prog->terms[i];
}
size_t bessel_num_eq_terms(const BesselFrontend *fe) {
    return (fe && fe->prog && fe->prog->n_terms > 0) ? (size_t)fe->prog->n_terms : 0;
}
int bessel_eq_term_kind(const BesselFrontend *fe, size_t i) {
    const SemTerm *t = term_at(fe, i);
    if (!t) return -1;
    return t->kind == SEM_TERM_KINETIC ? BESSEL_TERM_KINETIC
         : t->kind == SEM_TERM_POTENTIAL ? BESSEL_TERM_POTENTIAL : BESSEL_TERM_NONLINEAR;
}
double bessel_eq_term_value(const BesselFrontend *fe, size_t i) {
    const SemTerm *t = term_at(fe, i);
    return t ? t->value : 0.0;
}
const void *bessel_eq_term_coeff(const BesselFrontend *fe, size_t i) {
    const SemTerm *t = term_at(fe, i);
    return t ? (const void *)t->coeff : NULL;
}

/* ------------------------------------------------------------------------ */
/* Functions                                                                 */
/* ------------------------------------------------------------------------ */

/* FuncDef: sval = name; kids = return Type, ParamList, Block. */
const char *bessel_function_name(const void *fn) { return ident(CN(fn)); }
int bessel_function_return_kind(const void *fn) { return type_kind(kid(CN(fn), 0)); }
size_t bessel_function_num_params(const void *fn) { return nkids(kid(CN(fn), 1)); }

const char *bessel_function_param_name(const void *fn, size_t i) {
    return ident(kid(kid(CN(fn), 1), i));
}
int bessel_function_param_kind(const void *fn, size_t i) {
    return type_kind(kid(kid(kid(CN(fn), 1), i), 0));
}
static int64_t dim_value(const Node *e) {
    double re = 0.0, im = 0.0;
    return bessel_const_eval(e, &re, &im) ? (int64_t)llround(re) : 0;
}
/* Param: kids = Type, DimList */
int bessel_function_param_rank(const void *fn, size_t i) {
    return (int)nkids(kid(kid(kid(CN(fn), 1), i), 1));
}
int64_t bessel_function_param_dim(const void *fn, size_t i, size_t k) {
    return dim_value(kid(kid(kid(kid(CN(fn), 1), i), 1), k));
}
const void *bessel_function_body(const void *fn) { return kid(CN(fn), 2); }

/* ------------------------------------------------------------------------ */
/* Statements                                                                */
/* ------------------------------------------------------------------------ */

size_t bessel_block_num_stmts(const void *block) { return nkids(CN(block)); }
const void *bessel_block_stmt_at(const void *block, size_t i) { return kid(CN(block), i); }

int bessel_stmt_kind(const void *stmt) {
    const Node *n = CN(stmt);
    if (!n) return -1;
    switch (n->kind) {
    case K_RETURN:   return BF_STMT_RETURN;
    case K_IF:       return BF_STMT_IF;
    case K_FOR:      return BF_STMT_FOR;
    case K_WHILE:    return BF_STMT_WHILE;
    case K_DO_WHILE: return BF_STMT_DOWHILE;
    case K_ASSIGN:   return BF_STMT_ASSIGN;
    case K_VAR_DECL: return BF_STMT_DECL;
    case K_BLOCK:    return BF_STMT_BLOCK;
    default:
        warn_unmapped(n, "statement");
        return -1; /* MLIRGen skips unknown statements */
    }
}

int bessel_return_has_expr(const void *s) { return present(kid(CN(s), 0)) != NULL; }
const void *bessel_return_expr(const void *s) { return present(kid(CN(s), 0)); }

const void *bessel_if_cond(const void *s) { return kid(CN(s), 0); }
const void *bessel_if_then(const void *s) { return kid(CN(s), 1); }
int bessel_if_has_else(const void *s) { return present(kid(CN(s), 2)) != NULL; }
const void *bessel_if_else(const void *s) { return present(kid(CN(s), 2)); }

/* For: kids = init, cond, update, body (see ast_stmt.h) */
const void *bessel_for_init(const void *s)   { return present(kid(CN(s), 0)); }
const void *bessel_for_cond(const void *s)   { return present(kid(CN(s), 1)); }
const void *bessel_for_update(const void *s) { return present(kid(CN(s), 2)); }
const void *bessel_for_body(const void *s)   { return kid(CN(s), 3); }

/* name of the variable an lvalue (Ident or Index chain) writes */
static const char *lvalue_name(const Node *lv) {
    while (lv && lv->kind == K_INDEX) lv = kid(lv, 0);
    return (lv && lv->kind == K_IDENT) ? lv->sval : NULL;
}
/* does statement tree s assign the variable name? */
static int assigns_name(const Node *s, const char *name) {
    if (!s) return 0;
    if (s->kind == K_ASSIGN) {
        const char *w = lvalue_name(kid(s, 0));
        if (w && !strcmp(w, name)) return 1;
    }
    for (size_t i = 0; i < nkids(s); i++)
        if (assigns_name(kid(s, i), name)) return 1;
    return 0;
}
/* does expression e read a variable that body assigns? */
static int reads_assigned(const Node *e, const Node *body) {
    if (!e) return 0;
    if (e->kind == K_IDENT) return e->sval && assigns_name(body, e->sval);
    for (size_t i = 0; i < nkids(e); i++)
        if (reads_assigned(kid(e, i), body)) return 1;
    return 0;
}
static int is_name(const Node *n, const char *name) {
    return n && n->kind == K_IDENT && n->sval && !strcmp(n->sval, name);
}
int bessel_for_counted(const void *stmt, const char **ivar, const void **lower,
                       const void **upper, int *inclusive, int64_t *step) {
    const Node *s = CN(stmt);
    const Node *init = present(kid(s, 0)), *cond = present(kid(s, 1));
    const Node *upd = present(kid(s, 2)), *body = kid(s, 3);
    if (!init || init->kind != K_VAR_DECL || !init->sval || type_kind(kid(init, 0)) != 0 ||
        nkids(kid(init, 1)) != 0 || !present(kid(init, 2)))
        return 0;                                          /* int k = a */
    const char *k = init->sval;
    if (!cond || cond->kind != K_BINOP || !cond->sval || !is_name(kid(cond, 0), k)) return 0;
    int incl;
    if (!strcmp(cond->sval, "<")) incl = 0;                /* k < b */
    else if (!strcmp(cond->sval, "<=")) incl = 1;          /* k <= b */
    else return 0;
    if (!upd || upd->kind != K_ASSIGN || !upd->sval || !is_name(kid(upd, 0), k)) return 0;
    const Node *c = NULL, *r = kid(upd, 1);
    if (!strcmp(upd->sval, "+=")) c = r;                   /* k += c */
    else if (!strcmp(upd->sval, "=") && r && r->kind == K_BINOP && r->sval &&
             !strcmp(r->sval, "+"))                        /* k = k + c */
        c = is_name(kid(r, 0), k) ? kid(r, 1) : is_name(kid(r, 1), k) ? kid(r, 0) : NULL;
    if (!c || c->kind != K_INT_LIT || c->ival <= 0) return 0;
    if (assigns_name(body, k) || reads_assigned(kid(cond, 1), body)) return 0;
    *ivar = k; *lower = present(kid(init, 2)); *upper = kid(cond, 1);
    *inclusive = incl; *step = c->ival;
    return 1;
}

/* While: kids = cond, body.  DoWhile: kids = body, cond. */
const void *bessel_while_cond(const void *s) {
    return CN(s)->kind == K_DO_WHILE ? kid(CN(s), 1) : kid(CN(s), 0);
}
const void *bessel_while_body(const void *s) {
    return CN(s)->kind == K_DO_WHILE ? kid(CN(s), 0) : kid(CN(s), 1);
}

const char *bessel_assign_name(const void *s) {
    const Node *n = CN(s);
    if (!n) return NULL;
    if (n->kind == K_VAR_DECL) return n->sval;     /* VarDecl: sval = name */
    return ident(kid(n, 0));                       /* Assign: kids = lvalue, rhs */
}
const void *bessel_assign_rhs(const void *s) {
    const Node *n = CN(s);
    if (!n) return NULL;
    if (n->kind == K_VAR_DECL) return present(kid(n, 2));  /* kids = Type, Dims, init */
    return kid(n, 1);
}
const void *bessel_assign_lvalue(const void *s) { return kid(CN(s), 0); }
const char *bessel_assign_op(const void *s) { return CN(s)->sval ? CN(s)->sval : "="; }
int bessel_decl_kind(const void *d) { return type_kind(kid(CN(d), 0)); }
int bessel_decl_rank(const void *d) { return (int)nkids(kid(CN(d), 1)); }
int64_t bessel_decl_dim(const void *d, size_t k) { return dim_value(kid(kid(CN(d), 1), k)); }

/* ------------------------------------------------------------------------ */
/* Expressions                                                               */
/* ------------------------------------------------------------------------ */

int bessel_expr_kind(const void *e) {
    const Node *n = CN(e);
    if (!n) return -1;
    switch (n->kind) {
    case K_INT_LIT:  return BF_EXPR_INT;
    case K_REAL_LIT: return BF_EXPR_FLOAT;
    case K_IDENT:
    case K_CONST:    return BF_EXPR_VAR;
    case K_CALL:     return BF_EXPR_CALL;
    case K_BINOP:    return BF_EXPR_BINARY;
    case K_UNOP:     return BF_EXPR_UNARY;
    case K_ANNOT:    return BF_EXPR_ANNOT;
    case K_BOOL_LIT: return BF_EXPR_BOOL;
    case K_INDEX:    return BF_EXPR_INDEX;
    case K_INIT_LIST: return BF_EXPR_INITLIST;
    default:
        warn_unmapped(n, "expression");
        return -1;
    }
}

int64_t bessel_expr_int(const void *e)   { const Node *n = CN(e); return n ? n->ival : 0; }
double  bessel_expr_float(const void *e) { return num_of(CN(e)); }

/* The AST has no complex literal node (the imaginary unit is the predefined
 * name `i`, handled by MLIRGen). Kept for API completeness. */
double bessel_expr_complex_re(const void *e) {
    const Node *n = CN(e);
    return nkids(n) >= 2 ? num_of(kid(n, 0)) : 0.0;
}
double bessel_expr_complex_im(const void *e) {
    const Node *n = CN(e);
    return nkids(n) >= 2 ? num_of(kid(n, 1)) : num_of(n);
}

const char *bessel_expr_var(const void *e) { return ident(CN(e)); }

/* Call: sval = callee name, kids[0] = ArgList. */
const char *bessel_expr_call_name(const void *e) { return ident(CN(e)); }
size_t bessel_expr_call_num_args(const void *e) { return nkids(kid(CN(e), 0)); }
const void *bessel_expr_call_arg(const void *e, size_t i) { return kid(kid(CN(e), 0), i); }

/* Binary: sval = operator text, kids = lhs, rhs.
 * 0 + 1 - 2 * 3 / 4 ^ 5 %  |  6 <  7 <=  8 >  9 >=  10 ==  11 !=  |  12 &&  13 ||
 * Returns -1 for anything else (an unknown-operator message is printed). */
int bessel_expr_binop(const void *e) {
    const Node *n = CN(e);
    const char *op = n ? n->sval : NULL;
    if (!op) {
        fprintf(stderr,
                "bessel_frontend: binary node has no operator text "
                "(kind=%d label=\"%s\" nkids=%d line=%d)\n",
                n ? n->kind : -1, (n && n->name) ? n->name : "(null)",
                n ? n->nkids : 0, n ? n->line : 0);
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

/* Unary: sval = operator text, kids[0] = operand.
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
int bessel_expr_bool(const void *e) { return CN(e) && CN(e)->ival ? 1 : 0; }
const void *bessel_expr_index_base(const void *e) { return kid(CN(e), 0); }
const void *bessel_expr_index_idx(const void *e) { return kid(CN(e), 1); }
size_t bessel_initlist_num(const void *e) { return nkids(CN(e)); }
const void *bessel_initlist_item(const void *e, size_t i) { return kid(CN(e), i); }

int bessel_const_eval(const void *e, double *re, double *im) {
    double complex z = 0.0;
    double v = 0.0;
    Dim dim;
    *re = 0.0; *im = 0.0;
    if (simple_eval(g_fe, CN(e), &z)) { *re = creal(z); *im = cimag(z); return 1; }
    if (g_sema && sema_const_real(g_sema, MN(CN(e)), &v, &dim)) { *re = v; return 1; }
    return 0;
}

/* Annot: kids = expr, Unit. */
const void *bessel_expr_annot_inner(const void *e) { return kid(CN(e), 0); }
double bessel_expr_annot_scale(const void *e) {
    const Node *n = CN(e);
    double scale = 1.0;
    Dim dim;
    /* spec 2.1.5: a built-in constant is never rescaled by its unit */
    if (kid(n, 0) && kid(n, 0)->kind == K_CONST) return 1.0;
    if (g_sema && kid(n, 1) && sema_eval_unit(g_sema, kid(n, 1), &scale, &dim))
        return scale;
    return 1.0;
}

int bessel_const_lookup(const char *name, double *value) {
    double v = 0.0;
    Dim dim;
    if (!name || !sema_const_info(name, &v, &dim)) return 0;
    if (value) *value = v;
    return 1;
}

/* ------------------------------------------------------------------------ */
/* Physics declarations                                                      */
/* ------------------------------------------------------------------------ */

const char *bessel_phys_name(const void *d) { return ident(CN(d)); }

/* Initial: kids = params, rhs.  Operator / Observable: kids = defining expr. */
const void *bessel_phys_expr(const void *d) {
    const Node *n = CN(d);
    if (n && (n->kind == K_OPERATOR || n->kind == K_OBSERVABLE)) return kid(n, 0);
    return kid(n, 1);
}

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

int64_t bessel_phys_rank(const void *d) {
    size_t r = nkids(kid(CN(d), 0));
    return r > 0 ? (int64_t)r : 1;
}
const char *bessel_phys_coord_name(const void *d, size_t axis) {
    return ident(kid(kid(CN(d), 0), axis));
}

/* Equation class if the node carries one (K_EQ_DECL stores it in sval). */
const char *bessel_phys_equation(const void *d) {
    const Node *n = CN(d);
    return (n && n->sval) ? n->sval : "TDSE";
}
const void *bessel_eq_lhs(const void *d) { return kid(CN(d), 0); }
const void *bessel_eq_rhs(const void *d) { return kid(CN(d), 1); }