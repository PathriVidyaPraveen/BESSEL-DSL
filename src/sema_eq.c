#include <stdlib.h>
#include <string.h>
#include "sema.h"


/* helpers on nodes */

static int call_named(const Node *n, const char *name) {
    return n && n->kind == K_CALL && n->sval && strcmp(n->sval, name) == 0;
}

/* first argument of a call, or NULL */
static Node *call_arg0(const Node *n) {
    if (n && n->nkids > 0 && n->kids[0]->nkids > 0) return n->kids[0]->kids[0];
    return NULL;
}

/* is n the governed field used as a plain name */
static int is_field_ident(const Node *n, const char *field) {
    return n && n->kind == K_IDENT && n->sval && strcmp(n->sval, field) == 0;
}

/* does n use the governed field anywhere below it */
static int uses_field(Node *n, const char *field) {
    if (!n) return 0;
    if (is_field_ident(n, field)) return 1;
    for (int k = 0; k < n->nkids; k++)
        if (uses_field(n->kids[k], field)) return 1;
    return 0;
}

/* is there a ddt() anywhere below n */
static int has_ddt(Node *n) {
    if (!n) return 0;
    if (call_named(n, "ddt")) return 1;
    for (int k = 0; k < n->nkids; k++)
        if (has_ddt(n->kids[k])) return 1;
    return 0;
}

/* is there a Pauli (spin) operator below n */
static int has_spin(SemaCtx *ctx, Node *n) {
    if (!n) return 0;
    if (n->sval && (n->kind == K_IDENT || n->kind == K_CALL)) {
        Symbol *s = sema_lookup(ctx, n->sval);
        if (s && s->kind == SYM_PAULI) return 1;
    }
    for (int k = 0; k < n->nkids; k++)
        if (has_spin(ctx, n->kids[k])) return 1;
    return 0;
}

/* dimensions used by the built-ins */
static Dim dim_energy(void) { Dim d = dim_zero(); d.e[0]=1; d.e[1]=2; d.e[2]=-2; return d; }
static Dim dim_moment(void) { Dim d = dim_zero(); d.e[0]=1; d.e[1]=1; d.e[2]=-1; return d; }


/* operator built-in calls:
 * kinetic, potential, momentum, position, commutator, expectation.
 * Person 3 routes these here after the arguments are typed.
 */
Type *sema_check_operator_builtin(SemaCtx *ctx, Node *call, Type **argt, int nargs) {
    const char *name = call->sval;

    if (strcmp(name, "kinetic") == 0) {
        if (nargs != 1) { sema_error(ctx, call, "kinetic() takes 1 argument, got %d", nargs); return type_error(); }
        Type *m = argt[0];
        if (!m || type_is_error(m)) return type_error();
        if (m->kind != TY_VALUE || (m->scalar != SC_INT && m->scalar != SC_REAL)) {
            sema_error(ctx, call, "kinetic() needs a real scalar mass");
            return type_error();
        }
        Symbol *h = sema_lookup(ctx, "hbar");
        if (!h || h->kind != SYM_VAR || !h->is_global) {
            sema_error(ctx, call, "kinetic() needs a global 'hbar' declared before it");
            return type_error();
        }
        return type_operator(ctx, 0, ctx->dimensioned ? dim_energy() : dim_zero());
    }

    if (strcmp(name, "potential") == 0) {
        if (nargs != 1) { sema_error(ctx, call, "potential() takes 1 argument, got %d", nargs); return type_error(); }
        Type *v = argt[0];
        if (!v || type_is_error(v)) return type_error();
        int rf = v->kind == TY_FIELD && (v->scalar == SC_REAL || v->scalar == SC_INT);
        int rs = v->kind == TY_VALUE && (v->scalar == SC_REAL || v->scalar == SC_INT);
        if (!rf && !rs) { sema_error(ctx, call, "potential() argument must be a real field or scalar"); return type_error(); }
        return type_operator(ctx, 0, v->dim);
    }

    if (strcmp(name, "momentum") == 0 || strcmp(name, "position") == 0) {
        if (nargs != 0) { sema_error(ctx, call, "%s() takes no arguments", name); return type_error(); }
        if (ctx->domains.n != 1) {
            sema_error(ctx, call, "%s() is only defined in 1D programs (got %d axes)", name, ctx->domains.n);
            return type_error();
        }
        Dim d = dim_zero();
        if (ctx->dimensioned) d = (name[0] == 'm') ? dim_moment() : dim_base(1);
        return type_operator(ctx, 0, d);
    }

    if (strcmp(name, "commutator") == 0) {
        if (nargs != 2) { sema_error(ctx, call, "commutator() takes 2 arguments, got %d", nargs); return type_error(); }
        Type *a = argt[0], *b = argt[1];
        if (!a || !b || type_is_error(a) || type_is_error(b)) return type_error();
        if (a->kind != TY_OPERATOR || b->kind != TY_OPERATOR) {
            sema_error(ctx, call, "commutator() needs two operators");
            return type_error();
        }
        if (a->arity && b->arity && a->arity != b->arity) {
            sema_error(ctx, call, "commutator(): arities differ (%d vs %d)", a->arity, b->arity);
            return type_error();
        }
        int ar = a->arity ? a->arity : b->arity;
        return type_operator(ctx, ar, dim_mul(a->dim, b->dim));
    }

    if (strcmp(name, "expectation") == 0) {
        if (nargs != 2) { sema_error(ctx, call, "expectation() takes 2 arguments, got %d", nargs); return type_error(); }
        Type *a = argt[0], *f = argt[1];
        if (!a || !f || type_is_error(a) || type_is_error(f)) return type_error();
        if (a->kind != TY_OPERATOR) { sema_error(ctx, call, "expectation(): first argument must be an operator"); return type_error(); }
        if (f->kind != TY_FIELD)    { sema_error(ctx, call, "expectation(): second argument must be a field"); return type_error(); }
        if (a->arity && a->arity != f->arity) {
            sema_error(ctx, call, "expectation(): operator arity %d does not match field arity %d", a->arity, f->arity);
            return type_error();
        }
        /* [A] * [f]^2 * L^d */
        Dim d = dim_mul(a->dim, dim_mul(f->dim, f->dim));
        if (ctx->dimensioned && ctx->domains.n > 0)
            d = dim_mul(d, dim_pow(dim_base(1), (double)ctx->domains.n));
        return type_scalar(ctx, SC_COMPLEX, d);
    }

    return type_operator(ctx, 0, dim_zero());
}


/* operator algebra, called from check_binop when a side is an operator.
 * A +/- B need equal arity and dimension; A*B is composition;
 * c*A and A*c scale; A*field is an error (use A(field)).
 */
Type *sema_operator_binop(SemaCtx *ctx, Node *at, const char *op, Type *lt, Type *rt) {
    int lo = (lt->kind == TY_OPERATOR), ro = (rt->kind == TY_OPERATOR);
    int arity;

    if (lo && ro) {
        if (lt->arity && rt->arity && lt->arity != rt->arity) {
            sema_error(ctx, at, "operator arity mismatch in '%s': %d vs %d", op, lt->arity, rt->arity);
            return type_error();
        }
        arity = lt->arity ? lt->arity : rt->arity;
    } else {
        arity = lo ? lt->arity : rt->arity;
    }

    if (op[0] == '+' || op[0] == '-') {
        if (!(lo && ro)) { sema_error(ctx, at, "'%s' needs operators on both sides", op); return type_error(); }
        if (ctx->dimensioned && !dim_eq(lt->dim, rt->dim)) {
            sema_error(ctx, at, "operator '%s': operands have different dimensions", op);
            return type_error();
        }
        return type_operator(ctx, arity, lt->dim);
    }

    if (op[0] == '*') {
        if (lo && ro) return type_operator(ctx, arity, dim_mul(lt->dim, rt->dim));  /* composition */
        Type *other = lo ? rt : lt;
        if (other->kind == TY_VALUE && sema_is_numeric_scalar(other->scalar))       /* scaling */
            return type_operator(ctx, arity, dim_mul(lt->dim, rt->dim));
        if (other->kind == TY_FIELD) {
            sema_error(ctx, at, "'A * psi' is not operator application; write 'A(psi)'");
            return type_error();
        }
        sema_error(ctx, at, "'*' with an operator needs an operator or a scalar");
        return type_error();
    }

    sema_error(ctx, at, "operator '%s' is not defined on operators", op);
    return type_error();
}


/* operator declaration: operator H = expr; */
Type *sema_check_operator(SemaCtx *ctx, Node *op) {
    if (op->nkids < 1) return type_error();
    Type *t = sema_check_expr(ctx, op->kids[0]);
    if (!t || type_is_error(t)) return type_error();

    /* a k x k array is a matrix operator of arity k */
    if (t->kind == TY_ARRAY) {
        if (t->rank != 2 || t->shape[0] != t->shape[1] || t->shape[0] < 1) {
            sema_error(ctx, op, "operator '%s': array operator must be a square matrix", op->sval);
            return type_error();
        }
        if (!sema_is_numeric_scalar(t->scalar)) {
            sema_error(ctx, op, "operator '%s': matrix must have numeric elements", op->sval);
            return type_error();
        }
        return type_operator(ctx, t->shape[0], t->dim);
    }
    if (t->kind != TY_OPERATOR) {
        sema_error(ctx, op, "operator '%s': right-hand side must be an operator expression", op->sval);
        return type_error();
    }
    return t;
}


/* observable declaration: must be a value, not an operator */
Type *sema_check_observable(SemaCtx *ctx, Node *obs) {
    if (obs->nkids < 1) return type_error();
    Type *t = sema_check_expr(ctx, obs->kids[0]);
    if (!t || type_is_error(t)) return type_error();

    if (t->kind == TY_OPERATOR) {
        sema_error(ctx, obs, "observable '%s' must be a value, not an operator (use expectation)", obs->sval);
        return type_error();
    }
    if (t->kind != TY_VALUE && t->kind != TY_FIELD) {
        sema_error(ctx, obs, "observable '%s' must be a scalar or a field", obs->sval);
        return type_error();
    }
    return t;
}


/* ====================  equation classification  ==================== */

/* flatten a product (only '*') into a factor list */
static void collect_factors(Node *n, Node **fac, int *nf, int max) {
    if (n->kind == K_BINOP && n->sval && n->sval[0] == '*' && n->sval[1] == 0) {
        collect_factors(n->kids[0], fac, nf, max);
        collect_factors(n->kids[1], fac, nf, max);
        return;
    }
    if (*nf < max) fac[(*nf)++] = n;
}

/* role of one factor relative to the governed field */
enum { ROLE_COEFF, ROLE_LAP, ROLE_ABS, ROLE_FIELD, ROLE_OPAPPLY, ROLE_BAD };

static int factor_role(SemaCtx *ctx, Node *n, const char *field) {
    if (call_named(n, "laplacian") && is_field_ident(call_arg0(n), field))
        return ROLE_LAP;
    if (n->kind == K_BINOP && n->sval && n->sval[0] == '^' && n->sval[1] == 0 &&
        n->nkids > 1 && n->kids[1]->kind == K_INT_LIT && n->kids[1]->ival == 2 &&
        call_named(n->kids[0], "abs") && is_field_ident(call_arg0(n->kids[0]), field))
        return ROLE_ABS;
    if (is_field_ident(n, field))
        return ROLE_FIELD;
    if (n->kind == K_CALL && n->sval) {
        Symbol *s = sema_lookup(ctx, n->sval);
        if (s && s->kind == SYM_OPERATOR) return ROLE_OPAPPLY;
    }
    if (!uses_field(n, field)) return ROLE_COEFF;
    return ROLE_BAD;
}

/* multiply all coefficient factors as compile-time reals */
static int const_coeff(SemaCtx *ctx, Node **fac, int nf, const char *field, double *out) {
    double v = 1.0; int ok = 1;
    for (int k = 0; k < nf; k++) {
        if (factor_role(ctx, fac[k], field) != ROLE_COEFF) continue;
        double x; Dim d;
        if (sema_const_real(ctx, fac[k], &x, &d)) v *= x; else ok = 0;
    }
    *out = v;
    return ok;
}

static void push_term(SemTerm **arr, int *n, int *cap, SemTermKind kind, Node *coeff, double value) {
    if (*n == *cap) {
        int nc = *cap ? *cap * 2 : 4;
        SemTerm *na = realloc(*arr, (size_t)nc * sizeof *na);
        if (!na) { fprintf(stderr, "out of memory\n"); exit(2); }
        *arr = na; *cap = nc;
    }
    (*arr)[*n].kind = kind;
    (*arr)[*n].coeff = coeff;
    (*arr)[*n].value = value;
    (*n)++;
}

/* expand a declared operator body (acting on the field) into terms */
static void expand_op(SemaCtx *ctx, Node *def, const char *field, double coef,
                      SemTerm **arr, int *n, int *cap, int report, int depth) {
    if (!def || depth > 32) return;

    if (def->kind == K_BINOP && def->sval && def->sval[1] == 0) {
        if (def->sval[0] == '+') { expand_op(ctx, def->kids[0], field, coef,  arr,n,cap,report,depth+1);
                                   expand_op(ctx, def->kids[1], field, coef,  arr,n,cap,report,depth+1); return; }
        if (def->sval[0] == '-') { expand_op(ctx, def->kids[0], field, coef,  arr,n,cap,report,depth+1);
                                   expand_op(ctx, def->kids[1], field, -coef, arr,n,cap,report,depth+1); return; }
    }
    if (def->kind == K_UNOP && def->sval && def->sval[1] == 0) {
        if (def->sval[0] == '-') { expand_op(ctx, def->kids[0], field, -coef, arr,n,cap,report,depth+1); return; }
        if (def->sval[0] == '+') { expand_op(ctx, def->kids[0], field, coef,  arr,n,cap,report,depth+1); return; }
    }

    Node *fac[32]; int nf = 0;
    collect_factors(def, fac, &nf, 32);
    Node *prim = NULL; int nprim = 0; double cc = 1.0; int cc_ok = 1;
    for (int k = 0; k < nf; k++) {
        Node *f = fac[k];
        if (call_named(f, "kinetic") || call_named(f, "potential")) { prim = f; nprim++; continue; }
        if (f->kind == K_IDENT && f->sval) {
            Symbol *s = sema_lookup(ctx, f->sval);
            if (s && s->kind == SYM_PAULI) { if (report) sema_error(ctx, f, "spin operators are not allowed inside an equation body"); return; }
            if (s && s->kind == SYM_OPERATOR) { prim = f; nprim++; continue; }
        }
        double v; Dim d;
        if (sema_const_real(ctx, f, &v, &d)) cc *= v; else cc_ok = 0;
    }
    if (nprim != 1) { if (report) sema_error(ctx, def, "operator in an equation must reduce to kinetic and potential terms"); return; }
    if (!cc_ok)     { if (report) sema_error(ctx, def, "scalar coefficient of an operator must be a compile-time constant"); return; }

    double c2 = coef * cc;
    if (call_named(prim, "kinetic")) {
        Node *marg = call_arg0(prim);
        Symbol *hs = sema_lookup(ctx, "hbar");
        double hb, m; Dim d;
        if (!hs || !hs->decl || hs->decl->nkids < 3 || !sema_const_real(ctx, hs->decl->kids[2], &hb, &d)) {
            if (report) sema_error(ctx, prim, "kinetic() needs a constant 'hbar'"); return;
        }
        if (!marg || !sema_const_real(ctx, marg, &m, &d) || m == 0.0) {
            if (report) sema_error(ctx, prim, "kinetic() mass must be a nonzero constant"); return;
        }
        push_term(arr, n, cap, SEM_TERM_KINETIC, prim, c2 * (-(hb * hb) / (2.0 * m)));
    } else if (call_named(prim, "potential")) {
        push_term(arr, n, cap, SEM_TERM_POTENTIAL, call_arg0(prim), 0.0);
    } else {
        Symbol *s = sema_lookup(ctx, prim->sval);
        if (s && s->kind == SYM_OPERATOR && s->decl && s->decl->nkids > 0)
            expand_op(ctx, s->decl->kids[0], field, c2, arr, n, cap, report, depth + 1);
        else if (report) sema_error(ctx, prim, "cannot expand operator in equation");
    }
}

/* classify one additive term */
static void classify_term(SemaCtx *ctx, Node *term, const char *field, int sign,
                          SemTerm **arr, int *n, int *cap, int report) {
    if (has_spin(ctx, term)) {
        if (report) sema_error(ctx, term, "spin or matrix operators are not allowed inside an equation body");
        return;
    }

    Node *fac[32]; int nf = 0;
    collect_factors(term, fac, &nf, 32);
    int nlap = 0, nabs = 0, nfield = 0, nop = 0, nbad = 0, ncoeff = 0;
    Node *opf = NULL, *coeff1 = NULL;
    for (int k = 0; k < nf; k++) {
        switch (factor_role(ctx, fac[k], field)) {
        case ROLE_LAP:     nlap++; break;
        case ROLE_ABS:     nabs++; break;
        case ROLE_FIELD:   nfield++; break;
        case ROLE_OPAPPLY: nop++; opf = fac[k]; break;
        case ROLE_BAD:     nbad++; break;
        default:           ncoeff++; if (!coeff1) coeff1 = fac[k]; break;
        }
    }
    if (nbad) { if (report) sema_error(ctx, term, "equation term uses the field in an unsupported way"); return; }

    /* c * Op(psi): expand the operator */
    if (nop == 1 && nlap == 0 && nabs == 0 && nfield == 0) {
        double cc;
        if (!const_coeff(ctx, fac, nf, field, &cc)) { if (report) sema_error(ctx, term, "scalar coefficient of an operator must be a compile-time constant"); return; }
        Symbol *s = sema_lookup(ctx, opf->sval);
        if (s && s->kind == SYM_OPERATOR && s->decl && s->decl->nkids > 0)
            expand_op(ctx, s->decl->kids[0], field, sign * cc, arr, n, cap, report, 0);
        else if (report) sema_error(ctx, term, "cannot expand operator in equation");
        return;
    }
    /* kinetic: coeff * laplacian(psi) */
    if (nlap == 1 && nabs == 0 && nfield == 0 && nop == 0) {
        double cc;
        if (!const_coeff(ctx, fac, nf, field, &cc)) { if (report) sema_error(ctx, term, "kinetic coefficient must be a real compile-time constant"); return; }
        if (sign * cc == 0.0) { if (report) sema_error(ctx, term, "kinetic coefficient must be non-zero"); return; }
        push_term(arr, n, cap, SEM_TERM_KINETIC, ncoeff == 1 ? coeff1 : term, sign * cc);
        return;
    }
    /* nonlinear: coeff * abs(psi)^2 * psi */
    if (nabs == 1 && nfield == 1 && nlap == 0 && nop == 0) {
        double cc;
        if (!const_coeff(ctx, fac, nf, field, &cc)) { if (report) sema_error(ctx, term, "nonlinear coefficient must be a real compile-time constant"); return; }
        push_term(arr, n, cap, SEM_TERM_NONLINEAR, ncoeff == 1 ? coeff1 : term, sign * cc);
        return;
    }
    /* potential: coeff * psi, coeff real, may depend on coords or fields */
    if (nfield == 1 && nlap == 0 && nabs == 0 && nop == 0) {
        if (report) {
            for (int k = 0; k < nf; k++) {
                if (factor_role(ctx, fac[k], field) != ROLE_COEFF) continue;
                Type *t = sema_get_type(ctx, fac[k]);
                if (t && t->kind != TY_ERROR && t->scalar == SC_COMPLEX) {
                    sema_error(ctx, fac[k], "potential coefficient must be real-valued");
                    break;
                }
            }
        }
        push_term(arr, n, cap, SEM_TERM_POTENTIAL, ncoeff == 1 ? coeff1 : term, 0.0);
        return;
    }
    if (report) sema_error(ctx, term, "equation term does not match a kinetic, potential or nonlinear form");
}

/* walk a signed sum of terms */
static void walk_sum(SemaCtx *ctx, Node *n, const char *field, int sign,
                     SemTerm **arr, int *nt, int *cap, int report) {
    if (!n) return;
    if (n->kind == K_BINOP && n->sval && n->sval[1] == 0 && (n->sval[0] == '+' || n->sval[0] == '-')) {
        walk_sum(ctx, n->kids[0], field, sign, arr, nt, cap, report);
        walk_sum(ctx, n->kids[1], field, n->sval[0] == '+' ? sign : -sign, arr, nt, cap, report);
        return;
    }
    if (n->kind == K_UNOP && n->sval && n->sval[1] == 0) {
        if (n->sval[0] == '-') { walk_sum(ctx, n->kids[0], field, -sign, arr, nt, cap, report); return; }
        if (n->sval[0] == '+') { walk_sum(ctx, n->kids[0], field,  sign, arr, nt, cap, report); return; }
    }
    classify_term(ctx, n, field, sign, arr, nt, cap, report);
}


/* left and right hand side shape checks */

static int is_imag(SemaCtx *ctx, Node *n) {
    if (!n || n->kind != K_IDENT || !n->sval) return 0;
    Symbol *s = sema_lookup(ctx, n->sval);
    return s && s->kind == SYM_IMAG_UNIT;
}
static int is_hbar(Node *n) {
    return n && n->kind == K_IDENT && n->sval && strcmp(n->sval, "hbar") == 0;
}

/* count i, hbar and ddt on the TDSE/GPE left-hand side */
static int time_factors(SemaCtx *ctx, Node *n, int *ni, int *nh, int *nd,
                        const char **gov, int report) {
    if (n->kind == K_BINOP && n->sval && n->sval[0] == '*' && n->sval[1] == 0) {
        int l = time_factors(ctx, n->kids[0], ni, nh, nd, gov, report);
        int r = time_factors(ctx, n->kids[1], ni, nh, nd, gov, report);
        return l && r;
    }
    if (is_imag(ctx, n)) { (*ni)++; return 1; }
    if (is_hbar(n))      { (*nh)++; return 1; }
    if (call_named(n, "ddt")) {
        Node *a = call_arg0(n);
        if (a && a->kind == K_IDENT && a->sval) {
            Symbol *s = sema_lookup(ctx, a->sval);
            if (s && s->kind == SYM_FIELD) { (*nd)++; *gov = a->sval; return 1; }
        }
        if (report) sema_error(ctx, n, "ddt() must be applied to a declared field");
        return 0;
    }
    if (report) sema_error(ctx, n, "the left-hand side may only contain i, hbar and ddt(psi)");
    return 0;
}

static const char *check_time_lhs(SemaCtx *ctx, Node *lhs, int report) {
    int ni = 0, nh = 0, nd = 0; const char *gov = NULL;
    if (!time_factors(ctx, lhs, &ni, &nh, &nd, &gov, report)) return NULL;
    if (ni != 1 || nh != 1 || nd != 1) {
        if (report) sema_error(ctx, lhs, "left-hand side must be i * hbar * ddt(psi)");
        return NULL;
    }
    return gov;
}

/* TISE right-hand side must be E * psi */
static const char *check_tise_rhs(SemaCtx *ctx, Node *rhs, int report) {
    if (rhs->kind != K_BINOP || !rhs->sval || rhs->sval[0] != '*' || rhs->sval[1] != 0) {
        if (report) sema_error(ctx, rhs, "TISE right-hand side must be E * psi");
        return NULL;
    }
    Node *a = rhs->kids[0], *b = rhs->kids[1], *psi = NULL;
    if (a->kind == K_IDENT && a->sval && strcmp(a->sval, "E") == 0) psi = b;
    else if (b->kind == K_IDENT && b->sval && strcmp(b->sval, "E") == 0) psi = a;
    if (!psi || psi->kind != K_IDENT || !psi->sval) {
        if (report) sema_error(ctx, rhs, "TISE right-hand side must be E * psi");
        return NULL;
    }
    Symbol *s = sema_lookup(ctx, psi->sval);
    if (!s || s->kind != SYM_FIELD) {
        if (report) sema_error(ctx, psi, "TISE: '%s' is not a declared field", psi->sval);
        return NULL;
    }
    return psi->sval;
}

/* find governed field, collect terms, count kinds */
static const char *classify_equation(SemaCtx *ctx, Node *eq, int report,
                                     SemTerm **arr, int *nt, int *cap,
                                     int *nk, int *np, int *nn) {
    const char *cls = eq->sval;
    Node *lhs = eq->nkids > 0 ? eq->kids[0] : NULL;
    Node *rhs = eq->nkids > 1 ? eq->kids[1] : NULL;
    const char *gov = NULL; Node *ham = NULL;
    *nk = *np = *nn = 0;
    if (!lhs || !rhs) return NULL;

    if (!strcmp(cls, "TDSE") || !strcmp(cls, "GPE")) {
        gov = check_time_lhs(ctx, lhs, report);
        ham = rhs;
    } else if (!strcmp(cls, "TISE")) {
        if (report && (has_ddt(lhs) || has_ddt(rhs)))
            sema_error(ctx, eq, "a TISE equation must not contain ddt()");
        gov = check_tise_rhs(ctx, rhs, report);
        ham = lhs;
    } else {
        if (report) sema_error(ctx, eq, "unknown equation class '%s'", cls);
        return NULL;
    }
    if (!gov || !ham) return NULL;

    walk_sum(ctx, ham, gov, +1, arr, nt, cap, report);
    for (int k=0; k<*nt; k++) {
        if ((*arr)[k].kind == SEM_TERM_KINETIC)   (*nk)++;
        else if ((*arr)[k].kind == SEM_TERM_POTENTIAL) (*np)++;
        else (*nn)++;
    }
    return gov;
}


/* entry points called from sema.c */

void sema_check_equation(SemaCtx *ctx, Node *eq) {
    if (eq->nkids < 2) return;
    Node *lhs = eq->kids[0], *rhs = eq->kids[1];
    const char *cls = eq->sval;

    Type *lt = sema_check_expr(ctx, lhs);
    Type *rt = sema_check_expr(ctx, rhs);
    /* if either side has a type error it was already reported, stop here */
    if (!lt || !rt || type_is_error(lt) || type_is_error(rt)) return;

    /* both sides must agree in arity, and in dimension when dimensioned.
     * field dimensions come from their initial declarations */
    if (lt->arity != rt->arity)
        sema_error(ctx, eq, "both sides of the equation must have the same arity (%d vs %d)", lt->arity, rt->arity);
    else if (ctx->dimensioned && !dim_eq(lt->dim, rt->dim)) {
        char b1[96], b2[96];
        sema_error(ctx, eq, "both sides of the equation must have the same dimension (%s vs %s)",
                   dim_to_string(lt->dim, b1, sizeof b1), dim_to_string(rt->dim, b2, sizeof b2));
    }

    SemTerm *terms = NULL; int nt = 0, cap = 0, nk = 0, np = 0, nn = 0;
    const char *gov = classify_equation(ctx, eq, 1, &terms, &nt, &cap, &nk, &np, &nn);
    if (gov) {
        if (!strcmp(cls, "TDSE")) {
            if (nk != 1) sema_error(ctx, eq, "TDSE needs exactly one kinetic term");
            if (nn != 0) sema_error(ctx, eq, "TDSE must not contain a nonlinear term (use GPE)");
        } 
        else if (!strcmp(cls, "GPE")) {
            if (nk != 1) sema_error(ctx, eq, "GPE needs exactly one kinetic term");
            if (nn < 1)  sema_error(ctx, eq, "GPE needs at least one nonlinear term");
        } 
        else if (!strcmp(cls, "TISE")) {
            if (nk != 1) sema_error(ctx, eq, "TISE needs exactly one kinetic term");
            if (nn != 0) sema_error(ctx, eq, "TISE must not contain a nonlinear term");
        }
    }
    free(terms);
    (void)np;
}

void sema_record_fill_equation(SemaCtx *ctx, SemProgram *p) {
    /* observable field vs scalar */
    for (int k = 0; k < p->n_observables; k++) {
        Node *d = p->observables[k].decl;
        Type *t = (d && d->nkids > 0) ? sema_get_type(ctx, d->kids[0]) : NULL;
        p->observables[k].is_field = (t && t->kind == TY_FIELD) ? 1 : 0;
    }
    if (!p->equation) return;

    SemTerm *terms = NULL; int nt = 0, cap = 0, nk, np, nn;
    p->governed = classify_equation(ctx, p->equation, 0, &terms, &nt, &cap, &nk, &np, &nn);

    Symbol *s = sema_lookup(ctx, "hbar");
    double v; Dim d;
    p->hbar = (s && s->decl && s->decl->nkids >= 3 && sema_const_real(ctx, s->decl->kids[2], &v, &d)) ? v : 1.0;

    p->n_terms = nt;
    if (nt > 0) {
        p->terms = sema_alloc(ctx, (size_t)nt * sizeof *p->terms);
        for (int k=0; k<nt; k++) p->terms[k] = terms[k];
    }
    free(terms);
}