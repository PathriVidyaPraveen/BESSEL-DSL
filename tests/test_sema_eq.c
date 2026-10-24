/* Unit tests : operators, operator algebra, observables.
   Build and run with: make test-p6-unit
   OK(name, cond) passes when cond is true. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sema.h"

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fails++; printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

#define L 1, 1
static Node *ID(const char *s) { return nd_str(K_IDENT, "Ident", L, ex_strdup(s)); }

/* build a context with one 1D domain, a scalar field psi, a spinor field chi,
   a global hbar, and two operators H (any arity) and Sz (arity 2). */
static SemaCtx *setup(void) {
    Node *root = lst(NK_PROGRAM, "Program", L);
    SemaCtx *ctx = sema_create(root, "t6");

    /* one spatial axis so momentum()/position() are legal */
    Node *dom = ph_domain(ex_strdup("x"), L, nd_int(K_INT_LIT, "IntLit", L, 0),
                          nd_int(K_INT_LIT, "IntLit", L, 10),
                          nd_real(K_REAL_LIT, "RealLit", L, 0.1));
    sema_declare(ctx, "x", SYM_COORD, dom, NULL);
    nodelist_add(ctx, &ctx->domains, dom);

    /* global hbar = 1.0 so kinetic() is happy */
    Node *hb = dc_var_decl(ex_strdup("hbar"), L, dc_type("real", L),
                           lst(K_DIM_LIST, "DimList", L), nd_real(K_REAL_LIT, "RealLit", L, 1.0));
    sema_declare(ctx, "hbar", SYM_VAR, hb, type_scalar(ctx, SC_REAL, dim_zero()));

    sema_declare(ctx, "psi", SYM_FIELD, NULL, type_field(ctx, SC_COMPLEX, 1, dim_zero()));
    sema_declare(ctx, "chi", SYM_FIELD, NULL, type_field(ctx, SC_COMPLEX, 2, dim_zero()));
    sema_declare(ctx, "V",   SYM_FIELD, NULL, type_field(ctx, SC_REAL, 1, dim_zero()));
    sema_declare(ctx, "H",   SYM_OPERATOR, NULL, type_operator(ctx, 0, dim_zero()));
    sema_declare(ctx, "Sz",  SYM_OPERATOR, NULL, type_operator(ctx, 2, dim_zero()));
    return ctx;
}

int main(void) {
    SemaCtx *ctx = setup();
    int before;

    /* kinetic(mass): one real arg, needs hbar -> operator */
    {
        Type *m = type_scalar(ctx, SC_REAL, dim_zero());
        Type *at[1] = { m };
        Node *call = ex_call(ex_strdup("kinetic"), L, lst(K_ARG_LIST, "ArgList", L));
        Type *r = sema_check_operator_builtin(ctx, call, at, 1);
        CHECK(r && r->kind == TY_OPERATOR);
    }

    /* potential(V): real field -> operator */
    {
        Type *v = type_field(ctx, SC_REAL, 1, dim_zero());
        Type *at[1] = { v };
        Node *call = ex_call(ex_strdup("potential"), L, lst(K_ARG_LIST, "ArgList", L));
        Type *r = sema_check_operator_builtin(ctx, call, at, 1);
        CHECK(r && r->kind == TY_OPERATOR);
    }

    /* momentum(): no args, 1D -> operator */
    {
        Node *call = ex_call(ex_strdup("momentum"), L, lst(K_ARG_LIST, "ArgList", L));
        Type *r = sema_check_operator_builtin(ctx, call, NULL, 0);
        CHECK(r && r->kind == TY_OPERATOR);
    }

    /* expectation(H, psi): operator and field -> complex scalar */
    {
        Type *at[2] = { type_operator(ctx, 0, dim_zero()),
                        type_field(ctx, SC_COMPLEX, 1, dim_zero()) };
        Node *call = ex_call(ex_strdup("expectation"), L, lst(K_ARG_LIST, "ArgList", L));
        Type *r = sema_check_operator_builtin(ctx, call, at, 2);
        CHECK(r && r->kind == TY_VALUE && r->scalar == SC_COMPLEX);
    }

    /* expectation arity mismatch: Sz arity 2 with psi arity 1 -> error */
    {
        before = ctx->errors;
        Type *at[2] = { type_operator(ctx, 2, dim_zero()),
                        type_field(ctx, SC_COMPLEX, 1, dim_zero()) };
        Node *call = ex_call(ex_strdup("expectation"), L, lst(K_ARG_LIST, "ArgList", L));
        Type *r = sema_check_operator_builtin(ctx, call, at, 2);
        CHECK(type_is_error(r) && ctx->errors > before);
    }

    /* operator algebra: H + H -> operator */
    {
        Type *lo = type_operator(ctx, 0, dim_zero());
        Type *ro = type_operator(ctx, 0, dim_zero());
        Node *at = ID("plus");
        Type *r = sema_operator_binop(ctx, at, "+", lo, ro);
        CHECK(r && r->kind == TY_OPERATOR);
    }

    /* operator algebra: scalar * operator -> operator (scaling) */
    {
        Type *sc = type_scalar(ctx, SC_REAL, dim_zero());
        Type *op = type_operator(ctx, 0, dim_zero());
        Node *at = ID("scale");
        Type *r = sema_operator_binop(ctx, at, "*", sc, op);
        CHECK(r && r->kind == TY_OPERATOR);
    }

    /* operator algebra: operator * field is an error (must use A(psi)) */
    {
        before = ctx->errors;
        Type *op = type_operator(ctx, 0, dim_zero());
        Type *fl = type_field(ctx, SC_COMPLEX, 1, dim_zero());
        Node *at = ID("apply");
        Type *r = sema_operator_binop(ctx, at, "*", op, fl);
        CHECK(type_is_error(r) && ctx->errors > before);
    }

    /* observable that is a bare operator -> error */
    {
        before = ctx->errors;
        Node *obs = op_observable(ex_strdup("bad"), L, ID("H"));
        Type *r = sema_check_observable(ctx, obs);
        CHECK(type_is_error(r) && ctx->errors > before);
    }

    if (fails) printf("%d check(s) FAILED\n", fails);
    else       printf("all checks passed\n");
    sema_destroy(ctx);
    return fails ? 1 : 0;
}