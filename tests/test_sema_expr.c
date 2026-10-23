/* Run with:  make test-p3
  OK(name, expr, "type")  -> no error, exact type string
  ERR(name, expr, "msg")  -> exactly one error containing msg */
#define _GNU_SOURCE
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include "sema.h"

static SemaCtx *ctx;
static int total, fails, verbose;

// AST builders
#define L 1, 1
static Node *I(long v)            { return nd_int(K_INT_LIT, "IntLit", L, v); }
static Node *R(double v)          { return nd_real(K_REAL_LIT, "RealLit", L, v); }
static Node *B(int v)             { return nd_int(K_BOOL_LIT, "BoolLit", L, v); }
static Node *ID(const char *s)    { return nd_str(K_IDENT, "Ident", L, ex_strdup(s)); }
static Node *K(const char *s)     { return nd_str(K_CONST, "Const", L, ex_strdup(s)); }
static Node *BIN(const char *op, Node *a, Node *b) { return ex_binop(op, L, a, b); }
static Node *UN(const char *op, Node *a)           { return ex_unop(op, L, a); }
static Node *IDX(Node *a, Node *b)                 { return nd2(K_INDEX, "Index", L, a, b); }
static Node *UNAME(const char *s) { return nd_str(K_UNIT_NAME, "UnitName", L, ex_strdup(s)); }
static Node *UNIT(Node *u)        { return nd1(K_UNIT, "Unit", L, u); }
static Node *ANN(Node *e, Node *u){ return nd2(K_ANNOT, "Annot", L, e, UNIT(u)); }
static Node *call_(const char *f, Node **a, int n) {
    Node *args = lst(K_ARG_LIST, "ArgList", L);
    for (int k = 0; k < n; k++) lst_add(args, a[k]);
    return ex_call(ex_strdup(f), L, args);
}
#define CALL(f, ...) call_(f, (Node *[]){__VA_ARGS__}, (int)(sizeof((Node *[]){__VA_ARGS__}) / sizeof(Node *)))
#define CALL0(f)     call_(f, NULL, 0)
static Node *LIST(int n, ...) {
    Node *l = lst(K_INIT_LIST, "InitList", L);
    va_list ap; va_start(ap, n);
    for (int k = 0; k < n; k++) lst_add(l, va_arg(ap, Node *));
    va_end(ap);
    return l;
}
static Node *DIMS(int n, ...) {
    Node *l = lst(K_DIM_LIST, "DimList", L);
    va_list ap; va_start(ap, n);
    for (int k = 0; k < n; k++) lst_add(l, I(va_arg(ap, int)));
    va_end(ap);
    return l;
}
#define M5 ANN(I(5), UNAME("m"))
#define S3 ANN(I(3), UNAME("s"))
#define EV5 ANN(I(5), UNAME("eV"))

// runner
static void run(const char *desc, Node *e, const char *expect, const char *msg, int nerr_expected) {
    char *buf = NULL; size_t len = 0;
    FILE *cap = open_memstream(&buf, &len), *save = stderr;
    int before = ctx->errors;
    char tb[200];
    Type *t;
    const char *got;
    int nerr, ok;
    stderr = cap;
    t = sema_check_expr(ctx, e);
    fflush(cap); stderr = save; fclose(cap);
    nerr = ctx->errors - before;
    got = t ? type_to_string(t, tb, sizeof tb) : "(null)";
    if (expect) ok = (strcmp(got, expect) == 0 && nerr == 0);
    else        ok = (t && type_is_error(t) && nerr == nerr_expected && (!msg || strstr(buf, msg)));
    total++;
    if (!ok) {
        fails++;
        printf("FAIL  %-34s got '%s', %d error(s)%s%s\n", desc, got, nerr, len ? "\n      " : "", buf ? buf : "");
    } else if (verbose) {
        printf("ok    %-34s -> %s%s%s\n", desc, expect ? got : "ERROR: ", expect ? "" : "", expect ? "" : (buf ? buf : ""));
    }
    free(buf);
}
#define OK(desc, e, ty)        run(desc, e, ty, NULL, 0)
#define ERR(desc, e, msg)      run(desc, e, NULL, msg, 1)
#define ERRN(desc, e, msg, n)  run(desc, e, NULL, msg, n)

// context
static Symbol *declare_var(const char *ty, const char *name, Node *dims, Node *init, SymKind kind, Type *type) {
    Node *d = dc_var_decl(ex_strdup(name), L, dc_type(ty, L), dims ? dims : lst(K_DIM_LIST, "DimList", L),
                          init ? init : dc_empty(L));
    if (init) sema_check_expr(ctx, init);
    return sema_declare(ctx, d->sval, kind, d, type);
}

static void setup(void) {
    Dim en = dim_zero(), lm = dim_zero(), lmh = dim_zero();
    ctx = calloc(1, sizeof *ctx);
    ctx->filename = "t3";
    ctx->context = SCTX_GLOBAL;
    sema_info_init(ctx);
    sema_scope_push(ctx, SCOPE_PREDEFINED);
    sema_declare_predefined(ctx);
    sema_scope_push(ctx, SCOPE_GLOBAL);

    declare_var("real", "r", NULL, R(2.0), SYM_VAR, NULL);
    declare_var("int", "n", NULL, NULL, SYM_VAR, NULL);                 
    declare_var("int", "kn", NULL, I(2), SYM_VAR, NULL);                
    declare_var("bool", "flag", NULL, B(1), SYM_VAR, NULL);
    declare_var("real", "b", DIMS(1, 2), NULL, SYM_VAR, NULL);
    declare_var("complex", "z", NULL, NULL, SYM_VAR, NULL);
    declare_var("real", "a", DIMS(1, 3), NULL, SYM_VAR, NULL);          
    declare_var("complex", "M", DIMS(2, 2, 2), NULL, SYM_VAR, NULL);   
    declare_var("real", "hbar", NULL, ANN(K("REDUCED_PLANCK_CONSTANT"), nd2(K_UNIT_MUL, "UnitMul", L, UNAME("J"), UNAME("s"))),
                SYM_VAR, NULL);


    {
        Node *dom = ph_domain(ex_strdup("x"), L, I(0), R(100e-9), ANN(R(1e-10), UNAME("m")));
        for (int k = 0; k < dom->nkids; k++) sema_check_expr(ctx, dom->kids[k]);
        sema_declare(ctx, "x", SYM_COORD, dom, NULL);
        nodelist_add(ctx, &ctx->domains, dom);
    }

    sema_declare(ctx, "psi", SYM_FIELD, NULL, type_field(ctx, SC_COMPLEX, 1, dim_zero()));
    sema_declare(ctx, "chi", SYM_FIELD, NULL, type_field(ctx, SC_COMPLEX, 2, dim_zero()));
    en.e[0] = 1; en.e[1] = 2; en.e[2] = -2;
    sema_declare(ctx, "V", SYM_FIELD, NULL, type_field(ctx, SC_REAL, 1, en));
    lmh.e[1] = -0.5;
    sema_declare(ctx, "Vn", SYM_FIELD, NULL, type_field(ctx, SC_REAL, 1, dim_zero()));
    sema_declare(ctx, "psiL", SYM_FIELD, NULL, type_field(ctx, SC_COMPLEX, 1, lmh));
    (void)lm;
    {   
        Node *fd = ph_field(ex_strdup("phi"), L, dc_type("complex", L), DIMS(1, 2));
        sema_declare(ctx, "phi", SYM_FIELD, fd, NULL);
    }

    // operators
    sema_declare(ctx, "H", SYM_OPERATOR, NULL, type_operator(ctx, 0, dim_zero()));
    sema_declare(ctx, "T2", SYM_OPERATOR, NULL, type_operator(ctx, 2, dim_zero()));

    // function real gaussian(real x, real c, real w) { } 
    {
        Node *params = lst(K_PARAM_LIST, "ParamList", L);
        const char *pn[3] = { "x", "c", "w" };
        for (int k = 0; k < 3; k++) lst_add(params, dc_param(ex_strdup(pn[k]), L, dc_type("real", L), lst(K_DIM_LIST, "DimList", L)));
        Node *body = lst(K_BLOCK, "Block", L);
        lst_add(body, nd1(K_RETURN, "Return", L, ID("x")));
        sema_declare(ctx, "gaussian", SYM_FUNC,
                     dc_func_def(ex_strdup("gaussian"), L, dc_type("real", L), params, body), NULL);
    }
    // function real dot(real v[3]) 
    {
        Node *params = lst(K_PARAM_LIST, "ParamList", L);
        lst_add(params, dc_param(ex_strdup("v"), L, dc_type("real", L), DIMS(1, 3)));
        sema_declare(ctx, "dot", SYM_FUNC,
                     dc_func_def(ex_strdup("dot"), L, dc_type("real", L), params, lst(K_BLOCK, "Block", L)), NULL);
    }
}

int main(void) {
    verbose = 1;
    setup();

    // literals, identifiers, promotion 
    OK("int literal", I(1), "int");
    OK("real literal", R(2.5), "real");
    OK("bool literal", B(1), "bool");
    OK("imaginary unit", ID("i"), "complex");
    OK("int+real", BIN("+", I(1), R(2)), "real");
    OK("real+complex", BIN("+", R(1), ID("i")), "complex");
    OK("int/int is int", BIN("/", I(7), I(2)), "int");
    OK("int/real", BIN("/", I(7), R(2)), "real");
    ERR("undeclared name", ID("nope"), "undeclared name 'nope'");
    ERR("int/0", BIN("/", I(1), I(0)), "integer division by zero");

    // % and ^ 
    OK("int % int", BIN("%", I(5), I(2)), "int");
    ERR("real % int", BIN("%", R(5), I(2)), "only defined for int");
    OK("int^int is real", BIN("^", I(2), I(3)), "real");
    OK("complex^int", BIN("^", ID("z"), I(2)), "complex");

    // comparison / logic 
    OK("int<real", BIN("<", I(1), R(2)), "bool");
    ERR("complex < int", BIN("<", ID("z"), I(1)), "not defined for complex");
    OK("complex == complex", BIN("==", ID("z"), ID("z")), "bool");
    ERR("int && int", BIN("&&", I(1), I(2)), "must be bool");

    OK("-int", UN("-", I(3)), "int");
    ERR("-bool", UN("-", B(1)), "numeric operand");
    OK("{{0,1},{1,0}}", LIST(2, LIST(2, I(0), I(1)), LIST(2, I(1), I(0))), "int[2][2]");

    // indexing 
    OK("a[1]", IDX(ID("a"), I(1)), "real");
    OK("M[0][1]", IDX(IDX(ID("M"), I(0)), I(1)), "complex");
    ERR("real index", IDX(ID("a"), R(1.0)), "must be an int");
    ERR("index out of bounds", IDX(ID("a"), I(3)), "out of bounds");
    ERR("index a field", IDX(ID("psi"), I(0)), "cannot index a field");

    // math built-ins 
    OK("abs(complex)", CALL("abs", ID("i")), "real");
    OK("real(z)", CALL("real", ID("z")), "real");
    OK("conj(2.0)", CALL("conj", R(2.0)), "complex");
    OK("sqrt(z)", CALL("sqrt", ID("z")), "complex");
    OK("pow(z,z)", CALL("pow", ID("z"), ID("z")), "complex");
    OK("min(1,2.5)", CALL("min", I(1), R(2.5)), "real");
    OK("atan2(1,2)", CALL("atan2", I(1), I(2)), "real");
    ERR("abs(1,2)", CALL("abs", I(1), I(2)), "takes 1 argument, got 2");
    ERR("floor(z)", CALL("floor", ID("z")), "not defined for complex");

    // fields and physics built-ins 
    OK("abs(psi)^2", BIN("^", CALL("abs", ID("psi")), I(2)), "field real");
    OK("V*chi broadcasts", BIN("*", ID("Vn"), ID("chi")), "field complex[2]");
    ERR("psi+chi arity", BIN("+", ID("psi"), ID("chi")), "arity mismatch");
    OK("laplacian(psi)", CALL("laplacian", ID("psi")), "field complex");
    ERR("ddt outside equation", CALL("ddt", ID("psi")), "only allowed inside an equation");
    OK("integrate(abs(psi)^2)", CALL("integrate", BIN("^", CALL("abs", ID("psi")), I(2))), "real");
    ctx->eq_class = "TDSE";
    OK("ddt(psi) in TDSE", CALL("ddt", ID("psi")), "field complex");
    ctx->eq_class = NULL;

    // user function calls 
    OK("gaussian(1.0,2,3)", CALL("gaussian", R(1.0), I(2), I(3)), "real");
    ERR("gaussian arg count", CALL("gaussian", R(1.0), I(2)), "expects 3 arguments, got 2");
    ERR("gaussian bool arg", CALL("gaussian", R(1.0), B(1), I(2)), "must be real");

    // dimensioned program 
    ctx->dimensioned = 1;
    OK("5 [m]", M5, "real [L^1]");
    ERR("m + s", BIN("+", M5, S3), "dimension mismatch");
    OK("m + 0 (zero literal)", BIN("+", M5, I(0)), "real [L^1]");
    OK("m * s", BIN("*", M5, S3), "real [L^1 T^1]");
    OK("m^2", BIN("^", M5, I(2)), "real [L^2]");
    ERR("m^2.0", BIN("^", M5, R(2.0)), "compile-time integer");
    ERR("exp(m)", CALL("exp", M5), "must be dimensionless");
    ERR("m < s", BIN("<", M5, S3), "dimension mismatch");
    OK("laplacian(V)", CALL("laplacian", ID("V")), "field real [M^1 T^-2]");
    OK("integrate(|psiL|^2) dimensionless",
       CALL("integrate", BIN("^", CALL("abs", ID("psiL")), I(2))), "real");
    ctx->dimensioned = 0;

    printf("\n%d tests, %d failed\n", total, fails);
    return fails ? 1 : 0;
}