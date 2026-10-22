#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sema.h"

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fails++; printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)
static int near(double a, double b) { return fabs(a - b) <= 1e-12 * (fabs(a) + fabs(b) + 1e-300); }

static Dim D(double m, double l, double t) { Dim d = dim_zero(); d.e[0] = m; d.e[1] = l; d.e[2] = t; return d; }
static Node *lit_i(int64_t v) { return nd_int(K_INT_LIT, "IntLit", 1, 1, v); }
static Node *lit_r(double v)  { return nd_real(K_REAL_LIT, "RealLit", 1, 1, v); }
static Node *cst(const char *n) { return nd_str(K_CONST, "Const", 1, 1, ex_strdup(n)); }
static Node *un(const char *n)  { return nd_str(K_UNIT_NAME, "UnitName", 1, 1, ex_strdup(n)); }
static Node *unit(Node *e) { return nd1(K_UNIT, "Unit", 1, 1, e); }
static Node *umul(Node *a, Node *b) { return nd2(K_UNIT_MUL, "UnitMul", 1, 1, a, b); }
static Node *udiv(Node *a, Node *b) { return nd2(K_UNIT_DIV, "UnitDiv", 1, 1, a, b); }
static Node *upow(Node *b, int n)   { return ex_set_int(nd1(K_UNIT_POW, "UnitPow", 1, 1, b), n); }
static Node *ann(Node *e, Node *u)  { return nd2(K_ANNOT, "Annot", 1, 1, e, u); }
static Node *bin(const char *op, Node *a, Node *b) { return ex_binop(op, 1, 1, a, b); }
static Node *fn1(const char *f, Node *a) { return ex_call(ex_strdup(f), 1, 1, lst1(K_ARG_LIST, "ArgList", 1, 1, a)); }

int main(void) {
    Node *root = lst(NK_PROGRAM, "Program", 1, 1);
    SemaCtx *ctx = sema_create(root, "unit-test");
    double sc, rv; Dim d; ConstVal v; int64_t iv; char buf[128];
    int before;

    /* dimension algebra */
    CHECK(dim_eq(dim_mul(D(1,0,0), D(0,1,0)), D(1,1,0)));
    CHECK(dim_eq(dim_div(D(1,2,-2), D(1,0,0)), D(0,2,-2)));
    CHECK(dim_eq(dim_pow(D(0,1,0), -2), D(0,-2,0)));
    CHECK(dim_eq(dim_sqrt(D(0,2,0)), D(0,1,0)));
    CHECK(dim_is_zero(dim_zero()) && !dim_eq(D(0,1,0), D(0,0,1)));

    /* units */
    CHECK(sema_eval_unit(ctx, unit(umul(un("J"), un("s"))), &sc, &d) && near(sc, 1) && dim_eq(d, D(1,2,-1)));
    CHECK(sema_eval_unit(ctx, unit(un("cm")), &sc, &d) && near(sc, 1e-2) && dim_eq(d, D(0,1,0)));
    CHECK(sema_eval_unit(ctx, unit(udiv(nd(K_UNIT_ONE, "UnitOne", 1, 1), un("m"))), &sc, &d) && dim_eq(d, D(0,-1,0)));
    CHECK(sema_eval_unit(ctx, unit(udiv(un("m"), upow(un("s"), 2))), &sc, &d) && dim_eq(d, D(0,1,-2)));
    CHECK(sema_eval_unit(ctx, unit(un("eV")), &sc, &d) && near(sc, 1.602176634e-19) && dim_eq(d, D(1,2,-2)));
    before = ctx->errors;
    CHECK(!sema_eval_unit(ctx, unit(un("parsec")), &sc, &d) && ctx->errors == before + 1);

    /* constant evaluator */
    CHECK(sema_const_real(ctx, ann(lit_i(5), unit(un("eV"))), &rv, &d) && near(rv, 5 * 1.602176634e-19) && dim_eq(d, D(1,2,-2)));
    CHECK(sema_const_int(ctx, bin("/", lit_i(7), lit_i(2)), &iv) && iv == 3);
    CHECK(sema_const_real(ctx, bin("/", lit_i(7), lit_r(2.0)), &rv, &d) && near(rv, 3.5));
    CHECK(sema_const_real(ctx, bin("^", lit_i(2), lit_i(10)), &rv, NULL) && near(rv, 1024));
    CHECK(sema_const_real(ctx, bin("*", lit_i(2), cst("PI")), &rv, NULL) && near(rv, 2 * 3.141592653589793));
    CHECK(sema_const_real(ctx, bin("^", ann(lit_i(2), unit(un("m"))), lit_i(2)), &rv, &d) && near(rv, 4) && dim_eq(d, D(0,2,0)));
    CHECK(!sema_const_real(ctx, bin("^", ann(lit_i(2), unit(un("m"))), lit_r(2.0)), &rv, &d));
    CHECK(!sema_const_real(ctx, bin("+", ann(lit_i(1), unit(un("m"))), ann(lit_i(1), unit(un("s")))), &rv, &d));
    CHECK(sema_const_real(ctx, bin("+", lit_i(0), ann(lit_i(1), unit(un("m")))), &rv, &d) && dim_eq(d, D(0,1,0)));
    CHECK(sema_const_real(ctx, fn1("sqrt", lit_r(16.0)), &rv, NULL) && near(rv, 4));
    CHECK(sema_const_real(ctx, fn1("sqrt", ann(lit_r(16.0), unit(un("m")))), &rv, &d) && near(rv, 4) && dim_eq(d, D(0,0.5,0)));
    CHECK(!sema_const_real(ctx, fn1("exp", ann(lit_r(1.0), unit(un("m")))), &rv, &d));
    CHECK(sema_const_real(ctx, ann(cst("ELECTRON_MASS"), unit(un("kg"))), &rv, &d) && dim_eq(d, D(1,0,0)));
    CHECK(!sema_const_real(ctx, ann(cst("ELECTRON_MASS"), unit(un("m"))), &rv, &d));
    CHECK(sema_const_eval(ctx, bin("<", lit_i(1), lit_i(2)), &v) && v.scalar == SC_BOOL && v.i == 1);
    CHECK(!sema_const_real(ctx, ex_call(ex_strdup("foo"), 1, 1, lst(K_ARG_LIST, "ArgList", 1, 1)), &rv, &d));
    CHECK(!sema_const_real(ctx, nd_str(K_IDENT, "Ident", 1, 1, ex_strdup("zzz")), &rv, &d));
    {   /* global with constant initializer */
        Node *decl = dc_var_decl(ex_strdup("dt"), 1, 1, dc_type("real", 1, 1),
                                 lst(K_DIM_LIST, "DimList", 1, 1), lit_i(2));
        Node *use = nd_str(K_IDENT, "Ident", 1, 1, ex_strdup("dt"));
        CHECK(sema_declare(ctx, "dt", SYM_VAR, decl, NULL) != NULL);
        CHECK(sema_const_real(ctx, use, &rv, &d) && near(rv, 2));
        CHECK(!sema_const_int(ctx, use, &iv));          /* declared real */
    }

    /* unit-mode scan */
    CHECK(sema_scan_unit_mode(ctx, ann(lit_i(1), unit(un("m")))) == 1);
    CHECK(sema_scan_unit_mode(ctx, bin("+", cst("PI"), lit_i(1))) == 0);
    CHECK(sema_scan_unit_mode(ctx, cst("SQRT_2")) == 0);
    CHECK(sema_scan_unit_mode(ctx, cst("PLANCK_CONSTANT")) == 1);

    /* types, promotion, printing */
    {
        Type *te = type_scalar(ctx, SC_REAL, D(1,2,-2));
        Type *tf = type_field(ctx, SC_COMPLEX, 2, dim_zero());
        const char *sn; int ar; double dm[7];
        CHECK(strcmp(type_to_string(te, buf, sizeof buf), "real [M^1 L^2 T^-2]") == 0);
        CHECK(strcmp(type_to_string(tf, buf, sizeof buf), "field complex[2]") == 0);
        CHECK(sema_type_field_info(tf, &sn, &ar, dm) && strcmp(sn, "complex") == 0 && ar == 2);
        CHECK(!sema_type_field_info(te, &sn, &ar, dm));
        CHECK(type_equal(te, type_scalar(ctx, SC_REAL, D(1,2,-2))));
        CHECK(!type_equal(te, type_scalar(ctx, SC_INT, D(1,2,-2))));
        CHECK(type_is_error(type_error()));
        CHECK(sema_promote(SC_INT, SC_REAL) == SC_REAL);
        CHECK(sema_promote(SC_REAL, SC_COMPLEX) == SC_COMPLEX);
        CHECK(sema_promote(SC_BOOL, SC_INT) == SC_NONE);
        CHECK(sema_can_promote(SC_INT, SC_COMPLEX) && !sema_can_promote(SC_REAL, SC_INT));
    }

    /* K_ANNOT / K_CONST checking */
    before = ctx->errors;
    CHECK(type_is_error(sema_check_annot(ctx, ann(cst("PI"), unit(un("m"))))) && ctx->errors == before + 1);
    before = ctx->errors;
    {
        Type *t = sema_check_annot(ctx, ann(cst("ELECTRON_MASS"), unit(un("kg"))));
        CHECK(!type_is_error(t) && dim_eq(t->dim, D(1,0,0)) && ctx->errors == before);
        t = sema_check_annot(ctx, ann(lit_i(5), unit(un("eV"))));
        CHECK(!type_is_error(t) && t->scalar == SC_REAL && dim_eq(t->dim, D(1,2,-2)));
    }
    before = ctx->errors;
    CHECK(type_is_error(sema_check_annot(ctx, ann(nd_int(K_BOOL_LIT, "BoolLit", 1, 1, 1), unit(un("m"))))));
    CHECK(ctx->errors == before + 1);

    if (fails)  {
        printf("%d check(s) FAILED\n", fails);
    }
    else {
          printf("all checks passed\n");
    }  
    sema_destroy(ctx);
    return fails ? 1 : 0;
}