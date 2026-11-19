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

static const char *expr_str(const Node *n, char *buf, size_t size);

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
            const Node *al = call->nkids > 0 ? call->kids[0] : NULL;
            char b1[128], b2[128];
            sema_error(ctx, call, "expectation() arity mismatch -- operator %s expects arity %d, field %s has arity %d",
                       al && al->nkids > 0 ? expr_str(al->kids[0], b1, sizeof b1) : "?", a->arity,
                       al && al->nkids > 1 ? expr_str(al->kids[1], b2, sizeof b2) : "?", f->arity);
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

  
    Node *prim = NULL; int nprim = 0; double cc = 1.0; int cc_ok = 1;
    Node *curr = def;
    while (curr && curr->kind == K_BINOP && curr->sval && curr->sval[0] == '*' && curr->sval[1] == 0) {
        Node *r = curr->kids[1];
        if (call_named(r, "kinetic") || call_named(r, "potential")) { prim = r; nprim++; }
        else if (r->kind == K_IDENT && r->sval) {
            Symbol *s = sema_lookup(ctx, r->sval);
            if (s && s->kind == SYM_PAULI) { if (report) sema_error(ctx, r, "spin operators are not allowed inside an equation body"); return; }
            if (s && s->kind == SYM_OPERATOR) { prim = r; nprim++; }
            else { double v; Dim d; if (sema_const_real(ctx, r, &v, &d)) cc *= v; else cc_ok = 0; }
        } else {
            double v; Dim d;
            if (sema_const_real(ctx, r, &v, &d)) cc *= v; else cc_ok = 0;
        }
        curr = curr->kids[0];
    }
    if (curr) {
        if (call_named(curr, "kinetic") || call_named(curr, "potential")) { prim = curr; nprim++; }
        else if (curr->kind == K_IDENT && curr->sval) {
            Symbol *s = sema_lookup(ctx, curr->sval);
            if (s && s->kind == SYM_PAULI) { if (report) sema_error(ctx, curr, "spin operators are not allowed inside an equation body"); return; }
            if (s && s->kind == SYM_OPERATOR) { prim = curr; nprim++; }
            else { double v; Dim d; if (sema_const_real(ctx, curr, &v, &d)) cc *= v; else cc_ok = 0; }
        } else {
            double v; Dim d;
            if (sema_const_real(ctx, curr, &v, &d)) cc *= v; else cc_ok = 0;
        }
    }
    if (nprim != 1) { if (report) sema_error(ctx, def, "operator in an equation must reduce to kinetic and potential terms"); return; }
    if (!cc_ok)     { if (report) sema_error(ctx, def, "scalar coefficient of an operator must be a compile-time constant"); return; }

    double c2 = coef * cc;
    if (call_named(prim, "kinetic")) {
        Node *marg = call_arg0(prim);
        Symbol *hs = sema_lookup(ctx, "hbar");
        double hb, m; Dim d;
        if (!hs || !hs->decl || hs->decl->nkids < 3 || !sema_const_real(ctx, hs->decl->kids[2], &hb, &d)) {
            if (report) sema_error(ctx, prim, "kinetic() needs a constant 'hbar'");
            return;
        }
        if (!marg || !sema_const_real(ctx, marg, &m, &d) || m == 0.0) {
            if (report) sema_error(ctx, prim, "kinetic() mass must be a nonzero constant");
            return;
        }
        double kval = c2 * (-(hb * hb) / (2.0 * m));
        Node *cnode = nd_real(K_REAL_LIT, "RealLit", prim->line, prim->column, kval);
        push_term(arr, n, cap, SEM_TERM_KINETIC, cnode, kval);
    } 
    else if (call_named(prim, "potential")) {
        Node *pot_arg = call_arg0(prim);
        Node *cnode = pot_arg;
        if (c2 != 1.0) {
            cnode = ex_binop("*", prim->line, prim->column, nd_real(K_REAL_LIT, "RealLit", prim->line, prim->column, c2), pot_arg);
        }
        push_term(arr, n, cap, SEM_TERM_POTENTIAL, cnode, 0.0);
    } 
    else {
        Symbol *s = sema_lookup(ctx, prim->sval);
        if (s && s->kind == SYM_OPERATOR && s->decl && s->decl->nkids > 0)
            expand_op(ctx, s->decl->kids[0], field, c2, arr, n, cap, report, depth + 1);
        else if (report) sema_error(ctx, prim, "cannot expand operator in equation");
    }
}

/* Product term representations for normalization */
typedef struct {
    int sign;                   /* +1 or -1 */
    Node **nums;
    int n_nums;
    int cap_nums;
    Node **dens;
    int n_dens;
    int cap_dens;
    int nlap;
    int nabs;
    int nfield;
    int nop;
    int nbad;
    int bad_denom;
    Node *lap_node;
    Node *abs_node;
    Node *field_node;
    Node *op_node;
    Node *bad_node;
    Node *orig_node;
} TermProduct;

typedef struct {
    TermProduct *items;
    int count;
    int cap;
} TermProductList;

static void product_init(TermProduct *p) {
    memset(p, 0, sizeof *p);
    p->sign = 1;
}

static void product_add_num(TermProduct *p, Node *n) {
    if (p->n_nums == p->cap_nums) {
        p->cap_nums = p->cap_nums ? p->cap_nums * 2 : 4;
        p->nums = realloc(p->nums, (size_t)p->cap_nums * sizeof *p->nums);
    }
    p->nums[p->n_nums++] = n;
}

static void product_add_den(TermProduct *p, Node *n) {
    if (p->n_dens == p->cap_dens) {
        p->cap_dens = p->cap_dens ? p->cap_dens * 2 : 4;
        p->dens = realloc(p->dens, (size_t)p->cap_dens * sizeof *p->dens);
    }
    p->dens[p->n_dens++] = n;
}

static void product_copy(TermProduct *dst, const TermProduct *src) {
    *dst = *src;
    if (src->n_nums > 0) {
        dst->nums = malloc((size_t)src->n_nums * sizeof *dst->nums);
        memcpy(dst->nums, src->nums, (size_t)src->n_nums * sizeof *dst->nums);
        dst->cap_nums = src->n_nums;
    } else {
        dst->nums = NULL;
        dst->cap_nums = 0;
    }
    if (src->n_dens > 0) {
        dst->dens = malloc((size_t)src->n_dens * sizeof *dst->dens);
        memcpy(dst->dens, src->dens, (size_t)src->n_dens * sizeof *dst->dens);
        dst->cap_dens = src->n_dens;
    } else {
        dst->dens = NULL;
        dst->cap_dens = 0;
    }
}

static void product_free(TermProduct *p) {
    free(p->nums);
    free(p->dens);
    p->nums = NULL;
    p->dens = NULL;
}

static void plist_init(TermProductList *l) {
    l->items = NULL;
    l->count = 0;
    l->cap = 0;
}

static void plist_push(TermProductList *l, const TermProduct *p) {
    if (l->count == l->cap) {
        l->cap = l->cap ? l->cap * 2 : 4;
        l->items = realloc(l->items, (size_t)l->cap * sizeof *l->items);
    }
    product_copy(&l->items[l->count++], p);
}

static void plist_free(TermProductList *l) {
    for (int k = 0; k < l->count; k++) product_free(&l->items[k]);
    free(l->items);
    l->items = NULL;
    l->count = l->cap = 0;
}

static void product_multiply(TermProduct *out, const TermProduct *a, const TermProduct *b, int sign) {
    product_init(out);
    out->sign = sign * a->sign * b->sign;
    for (int k = 0; k < a->n_nums; k++) product_add_num(out, a->nums[k]);
    for (int k = 0; k < b->n_nums; k++) product_add_num(out, b->nums[k]);
    for (int k = 0; k < a->n_dens; k++) product_add_den(out, a->dens[k]);
    for (int k = 0; k < b->n_dens; k++) product_add_den(out, b->dens[k]);
    out->nlap = a->nlap + b->nlap;
    out->nabs = a->nabs + b->nabs;
    out->nfield = a->nfield + b->nfield;
    out->nop = a->nop + b->nop;
    out->nbad = a->nbad + b->nbad;
    out->lap_node = a->lap_node ? a->lap_node : b->lap_node;
    out->abs_node = a->abs_node ? a->abs_node : b->abs_node;
    out->field_node = a->field_node ? a->field_node : b->field_node;
    out->op_node = a->op_node ? a->op_node : b->op_node;
    out->bad_node = a->bad_node ? a->bad_node : b->bad_node;
    out->orig_node = a->orig_node ? a->orig_node : b->orig_node;
}

static void expand_products(SemaCtx *ctx, Node *n, const char *field, int sign, TermProductList *out, int report) {
    if (!n) return;
    if (n->kind == K_BINOP && n->sval && n->sval[1] == 0) {
        if (n->sval[0] == '+') {
            expand_products(ctx, n->kids[0], field, sign, out, report);
            expand_products(ctx, n->kids[1], field, sign, out, report);
            return;
        }
        if (n->sval[0] == '-') {
            expand_products(ctx, n->kids[0], field, sign, out, report);
            expand_products(ctx, n->kids[1], field, -sign, out, report);
            return;
        }
        if (n->sval[0] == '*') {
            TermProductList left, right;
            plist_init(&left); plist_init(&right);
            expand_products(ctx, n->kids[0], field, +1, &left, report);
            expand_products(ctx, n->kids[1], field, +1, &right, report);
            for (int i = 0; i < left.count; i++) {
                for (int j = 0; j < right.count; j++) {
                    TermProduct prod;
                    product_multiply(&prod, &left.items[i], &right.items[j], sign);
                    if (!prod.orig_node) prod.orig_node = n;
                    plist_push(out, &prod);
                    product_free(&prod);
                }
            }
            plist_free(&left);
            plist_free(&right);
            return;
        }
        if (n->sval[0] == '/') {
            Node *den = n->kids[1];
            if (uses_field(den, field)) {
                TermProduct bad_p;
                product_init(&bad_p);
                bad_p.sign = sign;
                bad_p.nbad = 1;
                bad_p.bad_denom = 1;
                bad_p.bad_node = den;
                bad_p.orig_node = n;
                plist_push(out, &bad_p);
                product_free(&bad_p);
                return;
            }
            TermProductList left;
            plist_init(&left);
            expand_products(ctx, n->kids[0], field, sign, &left, report);
            for (int i = 0; i < left.count; i++) {
                product_add_den(&left.items[i], den);
                if (!left.items[i].orig_node) left.items[i].orig_node = n;
                plist_push(out, &left.items[i]);
            }
            plist_free(&left);
            return;
        }
    }
    if (n->kind == K_UNOP && n->sval && n->sval[1] == 0) {
        if (n->sval[0] == '-') {
            expand_products(ctx, n->kids[0], field, -sign, out, report);
            return;
        }
        if (n->sval[0] == '+') {
            expand_products(ctx, n->kids[0], field, sign, out, report);
            return;
        }
    }

   
    TermProduct p;
    product_init(&p);
    p.sign = sign;
    p.orig_node = n;
    int role = factor_role(ctx, n, field);
    switch (role) {
    case ROLE_LAP:     p.nlap = 1; p.lap_node = n; break;
    case ROLE_ABS:     p.nabs = 1; p.abs_node = n; break;
    case ROLE_FIELD:   p.nfield = 1; p.field_node = n; break;
    case ROLE_OPAPPLY: p.nop = 1; p.op_node = n; break;
    case ROLE_BAD:     p.nbad = 1; p.bad_node = n; break;
    default:           product_add_num(&p, n); break;
    }
    plist_push(out, &p);
    product_free(&p);
}

static int const_product_coeff(SemaCtx *ctx, const TermProduct *p, double *out) {
    double num = 1.0;
    for (int k = 0; k < p->n_nums; k++) {
        double v; Dim d;
        if (!sema_const_real(ctx, p->nums[k], &v, &d)) return 0;
        num *= v;
    }
    double den = 1.0;
    for (int k = 0; k < p->n_dens; k++) {
        double v; Dim d;
        if (!sema_const_real(ctx, p->dens[k], &v, &d)) return 0;
        if (v == 0.0) return 0;
        den *= v;
    }
    *out = (double)p->sign * (num / den);
    return 1;
}

static Node *build_coeff_ast(SemaCtx *ctx, const TermProduct *p, int line, int col) {
    (void)ctx;
    Node *res = NULL;
    if (p->n_nums == 0) {
        res = nd_real(K_REAL_LIT, "RealLit", line, col, 1.0);
    } else {
        res = p->nums[0];
        for (int k = 1; k < p->n_nums; k++) {
            res = ex_binop("*", line, col, res, p->nums[k]);
        }
    }
    for (int k = 0; k < p->n_dens; k++) {
        res = ex_binop("/", line, col, res, p->dens[k]);
    }
    if (p->sign < 0) {
        res = ex_unop("-", line, col, res);
    }
    return res;
}


static void walk_sum(SemaCtx *ctx, Node *n, const char *field, int sign,
                     SemTerm **arr, int *nt, int *cap, int report) {
    TermProductList plist;
    plist_init(&plist);
    expand_products(ctx, n, field, sign, &plist, report);

    for (int i = 0; i < plist.count; i++) {
        TermProduct *p = &plist.items[i];
        int line = p->orig_node ? p->orig_node->line : 1;
        int col = p->orig_node ? p->orig_node->column : 1;

        if (has_spin(ctx, p->orig_node)) {
            if (report) sema_error(ctx, p->orig_node, "spin or matrix operators are not allowed inside an equation body");
            continue;
        }
        if (p->nbad > 0) {
            if (report) {
                if (p->bad_denom) {
                    sema_error(ctx, p->bad_node ? p->bad_node : p->orig_node, "field '%s' cannot appear in a denominator", field);
                } else {
                    sema_error(ctx, p->bad_node ? p->bad_node : p->orig_node, "equation term uses the field in an unsupported way");
                }
            }
            continue;
        }

        
        int div_by_zero = 0;
        for (int k = 0; k < p->n_dens; k++) {
            double dv; Dim dd;
            if (sema_const_real(ctx, p->dens[k], &dv, &dd) && dv == 0.0) {
                if (report) sema_error(ctx, p->dens[k], "division by zero in equation term");
                div_by_zero = 1;
                break;
            }
        }
        if (div_by_zero) continue;

    
        if (p->nop == 1 && p->nlap == 0 && p->nabs == 0 && p->nfield == 0) {
            double cc;
            if (!const_product_coeff(ctx, p, &cc)) {
                if (report) sema_error(ctx, p->orig_node, "scalar coefficient of an operator must be a compile-time constant");
                continue;
            }
            Symbol *s = sema_lookup(ctx, p->op_node->sval);
            if (s && s->kind == SYM_OPERATOR && s->decl && s->decl->nkids > 0)
                expand_op(ctx, s->decl->kids[0], field, cc, arr, nt, cap, report, 0);
            else if (report) sema_error(ctx, p->op_node, "cannot expand operator in equation");
            continue;
        }

       
        if (p->nlap == 1 && p->nabs == 0 && p->nfield == 0 && p->nop == 0) {
            double cc;
            if (!const_product_coeff(ctx, p, &cc)) {
                if (report) sema_error(ctx, p->orig_node, "kinetic coefficient must be a real compile-time constant");
                continue;
            }
            if (cc == 0.0) {
                if (report) sema_error(ctx, p->orig_node, "kinetic coefficient must be non-zero");
                continue;
            }
            Node *coeff_ast = build_coeff_ast(ctx, p, line, col);
            push_term(arr, nt, cap, SEM_TERM_KINETIC, coeff_ast, cc);
            continue;
        }

       
        if (p->nabs == 1 && p->nfield == 1 && p->nlap == 0 && p->nop == 0) {
            double cc;
            if (!const_product_coeff(ctx, p, &cc)) {
                if (report) sema_error(ctx, p->orig_node, "nonlinear coefficient must be a real compile-time constant");
                continue;
            }
            Node *coeff_ast = build_coeff_ast(ctx, p, line, col);
            push_term(arr, nt, cap, SEM_TERM_NONLINEAR, coeff_ast, cc);
            continue;
        }

       
        if (p->nfield == 1 && p->nlap == 0 && p->nabs == 0 && p->nop == 0) {
            if (report) {
                for (int k = 0; k < p->n_nums; k++) {
                    Type *t = sema_get_type(ctx, p->nums[k]);
                    if (t && t->kind != TY_ERROR && t->scalar == SC_COMPLEX) {
                        sema_error(ctx, p->nums[k], "potential coefficient must be real-valued");
                        break;
                    }
                }
                for (int k = 0; k < p->n_dens; k++) {
                    Type *t = sema_get_type(ctx, p->dens[k]);
                    if (t && t->kind != TY_ERROR && t->scalar == SC_COMPLEX) {
                        sema_error(ctx, p->dens[k], "potential coefficient must be real-valued");
                        break;
                    }
                }
            }
            Node *coeff_ast = build_coeff_ast(ctx, p, line, col);
            push_term(arr, nt, cap, SEM_TERM_POTENTIAL, coeff_ast, 0.0);
            continue;
        }

        if (report) sema_error(ctx, p->orig_node, "equation term does not match a kinetic, potential or nonlinear form");
    }

    plist_free(&plist);
}


/* left and right hand side shape checks */

static int is_imag(SemaCtx *ctx, Node *n) {
    if (!n || n->kind != K_IDENT || !n->sval) return 0;
    Symbol *s = sema_lookup(ctx, n->sval);
    return s && s->kind == SYM_IMAG_UNIT;
}
/* count i, hbar and ddt on the TDSE/GPE left-hand side (spec 6.4: the
 * product of i, a positive real constant hbar and ddt(psi), in any order).
 * The value of the hbar factor is returned in *hb. */
static int time_factors(SemaCtx *ctx, Node *n, int *ni, int *nh, int *nd,
                        const char **gov, double *hb, int report) {
    if (n->kind == K_BINOP && n->sval && n->sval[0] == '*' && n->sval[1] == 0) {
        int l = time_factors(ctx, n->kids[0], ni, nh, nd, gov, hb, report);
        int r = time_factors(ctx, n->kids[1], ni, nh, nd, gov, hb, report);
        return l && r;
    }
    if (is_imag(ctx, n)) { (*ni)++; return 1; }
    if (call_named(n, "ddt")) {
        Node *a = call_arg0(n);
        if (a && a->kind == K_IDENT && a->sval) {
            Symbol *s = sema_lookup(ctx, a->sval);
            if (s && s->kind == SYM_FIELD) { (*nd)++; *gov = a->sval; return 1; }
        }
        if (report) sema_error(ctx, n, "ddt() must be applied to a declared field");
        return 0;
    }
    {
        Type *t = sema_get_type(ctx, n);
        double v; Dim d;
        if (t && !type_is_error(t) && t->kind == TY_VALUE &&
            (t->scalar == SC_INT || t->scalar == SC_REAL) && sema_const_real(ctx, n, &v, &d)) {
            if (!(v > 0.0)) {
                if (report) sema_error(ctx, n, "hbar on the left-hand side must be a positive constant, got %g", v);
                return 0;
            }
            (*nh)++;
            *hb = v;
            return 1;
        }
    }
    if (report) sema_error(ctx, n, "the left-hand side may only contain i, a positive real constant hbar and ddt(psi)");
    return 0;
}

static const char *check_time_lhs(SemaCtx *ctx, Node *lhs, double *hb, int report) {
    int ni = 0, nh = 0, nd = 0; const char *gov = NULL;
    if (!time_factors(ctx, lhs, &ni, &nh, &nd, &gov, hb, report)) return NULL;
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
                                     int *nk, int *np, int *nn, double *hb) {
    const char *cls = eq->sval;
    Node *lhs = eq->nkids > 0 ? eq->kids[0] : NULL;
    Node *rhs = eq->nkids > 1 ? eq->kids[1] : NULL;
    const char *gov = NULL; Node *ham = NULL;
    *nk = *np = *nn = 0;
    if (!lhs || !rhs) return NULL;

    if (!strcmp(cls, "TDSE") || !strcmp(cls, "GPE")) {
        gov = check_time_lhs(ctx, lhs, hb, report);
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


/* short source text of an expression, for diagnostics */
static void expr_text(const Node *n, char *buf, size_t size, size_t *pos) {
    if (!n || *pos + 1 >= size) return;
#define PUT(...) do { int w_ = snprintf(buf + *pos, size - *pos, __VA_ARGS__); \
                      if (w_ > 0) *pos = (*pos + (size_t)w_ < size) ? *pos + (size_t)w_ : size - 1; } while (0)
    switch (n->kind) {
    case K_INT_LIT:  PUT("%lld", (long long)n->ival); break;
    case K_REAL_LIT: PUT("%g", n->fval); break;
    case K_BOOL_LIT: PUT("%s", n->ival ? "true" : "false"); break;
    case K_CONST: case K_IDENT: PUT("%s", n->sval ? n->sval : "?"); break;
    case K_UNOP:
        PUT("%s", n->sval ? n->sval : "");
        if (n->nkids) expr_text(n->kids[0], buf, size, pos);
        break;
    case K_BINOP:
        if (n->nkids < 2) break;
        expr_text(n->kids[0], buf, size, pos);
        PUT(" %s ", n->sval ? n->sval : "?");
        expr_text(n->kids[1], buf, size, pos);
        break;
    case K_CALL:
        PUT("%s(", n->sval ? n->sval : "?");
        if (n->nkids > 0)
            for (int k = 0; k < n->kids[0]->nkids; k++) {
                if (k) PUT(", ");
                expr_text(n->kids[0]->kids[k], buf, size, pos);
            }
        PUT(")");
        break;
    case K_ANNOT:
        if (n->nkids) expr_text(n->kids[0], buf, size, pos);
        PUT(" @ (...)");
        break;
    default: PUT("..."); break;
    }
#undef PUT
}

static const char *expr_str(const Node *n, char *buf, size_t size) {
    size_t pos = 0;
    if (size) buf[0] = '\0';
    expr_text(n, buf, size, &pos);
    return buf;
}

/* a dimension as a unit name when it has a common one: [J], [m], ... */
static const char *dim_name(Dim d, char *buf, size_t size) {
    static const struct { const char *name; double e[DIM_N]; } named[] = {
        { "J",   {1, 2, -2, 0, 0, 0, 0} }, { "J*s", {1, 2, -1, 0, 0, 0, 0} },
        { "m",   {0, 1, 0, 0, 0, 0, 0} },  { "s",   {0, 0, 1, 0, 0, 0, 0} },
        { "kg",  {1, 0, 0, 0, 0, 0, 0} },  { "1/m", {0, -1, 0, 0, 0, 0, 0} },
    };
    for (size_t k = 0; k < sizeof named / sizeof named[0]; k++) {
        Dim n; memcpy(n.e, named[k].e, sizeof n.e);
        if (dim_eq(d, n)) { snprintf(buf, size, "[%s]", named[k].name); return buf; }
    }
    return dim_to_string(d, buf, size);
}

/* first governed-field identifier below n */
static Node *find_field_ident(SemaCtx *ctx, Node *n) {
    if (!n) return NULL;
    if (n->kind == K_IDENT && n->sval) {
        Symbol *s = sema_lookup(ctx, n->sval);
        if (s && s->kind == SYM_FIELD) return n;
    }
    for (int k = 0; k < n->nkids; k++) {
        Node *f = find_field_ident(ctx, n->kids[k]);
        if (f) return f;
    }
    return NULL;
}

/* additive terms of a side: a + b - c, unary +/- */
static void collect_terms(Node *n, Node ***out, int *cnt, int *cap) {
    if (!n) return;
    if (n->kind == K_BINOP && n->sval && n->sval[1] == 0 &&
        (n->sval[0] == '+' || n->sval[0] == '-') && n->nkids == 2) {
        collect_terms(n->kids[0], out, cnt, cap);
        collect_terms(n->kids[1], out, cnt, cap);
        return;
    }
    if (n->kind == K_UNOP && n->sval && n->sval[1] == 0 &&
        (n->sval[0] == '+' || n->sval[0] == '-') && n->nkids == 1) {
        collect_terms(n->kids[0], out, cnt, cap);
        return;
    }
    if (*cnt == *cap) {
        *cap = *cap ? 2 * *cap : 8;
        *out = realloc(*out, (size_t)*cap * sizeof **out);
        if (!*out) { fprintf(stderr, "out of memory\n"); exit(2); }
    }
    (*out)[(*cnt)++] = n;
}

/* Spec 6.5: in a dimensioned program, every term of the Hamiltonian side must
 * have the dimension of the other side; a mismatch is reported once per term,
 * naming the coefficient of the field. Returns 1 if an error was reported. */
static int check_term_dims(SemaCtx *ctx, Node *ham, Type *want) {
    Node **terms = NULL; int nt = 0, cap = 0, bad = 0;
    collect_terms(ham, &terms, &nt, &cap);
    for (int k = 0; k < nt; k++) {
        Node *t = terms[k];
        Type *tt = sema_check_expr(ctx, t);
        if (!tt || type_is_error(tt)) { bad = 1; continue; }
        if (tt->kind != TY_FIELD && tt->kind != TY_VALUE) continue;
        if (dim_eq(tt->dim, want->dim)) continue;
        Node *f = find_field_ident(ctx, t);
        Type *ft = f ? sema_get_type(ctx, f) : NULL;
        Dim fd = (ft && !type_is_error(ft)) ? ft->dim : dim_zero();
        Dim have = dim_div(tt->dim, fd), exp = dim_div(want->dim, fd);
        char b1[96], b2[96], b3[160];
        const Node *coeff = t;
        if (f && t->kind == K_BINOP && t->sval && !strcmp(t->sval, "*") && t->nkids == 2) {
            if (t->kids[1] == f) coeff = t->kids[0];
            else if (t->kids[0] == f) coeff = t->kids[1];
        }
        if (f && coeff != t) {
            if (dim_is_zero(have))
                sema_error(ctx, t, "dimensional mismatch in equation body -- the coefficient `%s' of %s is dimensionless, expected %s",
                           expr_str(coeff, b3, sizeof b3), f->sval, dim_name(exp, b2, sizeof b2));
            else
                sema_error(ctx, t, "dimensional mismatch in equation body -- the coefficient `%s' of %s has dimension %s, expected %s",
                           expr_str(coeff, b3, sizeof b3), f->sval, dim_name(have, b1, sizeof b1),
                           dim_name(exp, b2, sizeof b2));
        } else {
            sema_error(ctx, t, "dimensional mismatch in equation body -- the term `%s' has dimension %s, expected %s",
                       expr_str(t, b3, sizeof b3), dim_name(tt->dim, b1, sizeof b1),
                       dim_name(want->dim, b2, sizeof b2));
        }
        bad = 1;
    }
    free(terms);
    return bad;
}

/* entry points called from sema.c */

void sema_check_equation(SemaCtx *ctx, Node *eq) {
    if (eq->nkids < 2) return;
    Node *lhs = eq->kids[0], *rhs = eq->kids[1];
    const char *cls = eq->sval;
    int tise = cls && !strcmp(cls, "TISE");
    Node *ham = tise ? lhs : rhs, *other = tise ? rhs : lhs;

    /* the non-Hamiltonian side first, so the terms can be compared with it */
    Type *ot = sema_check_expr(ctx, other);
    if (ctx->dimensioned && ot && !type_is_error(ot) && check_term_dims(ctx, ham, ot))
        return;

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
    int errs_before = ctx->errors;
    double hb = 0.0;
    const char *gov = classify_equation(ctx, eq, 1, &terms, &nt, &cap, &nk, &np, &nn, &hb);
    if (gov && ctx->errors == errs_before) {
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
            /* H = c * laplacian + V has a lowest eigenvalue only when c < 0
             * (c = -hbar^2 / 2m); with c > 0 the spectrum has no bottom */
            for (int i = 0; i < nt; i++)
                if (terms[i].kind == SEM_TERM_KINETIC && !(terms[i].value < 0.0))
                    sema_error(ctx, eq, "TISE kinetic coefficient must be negative (H = -hbar^2/(2m) laplacian(psi) + V psi)");
            /* the TISE solver handles a one-component field only */
            if (lt->arity != 1)
                sema_error(ctx, eq, "TISE field must have one component (a spinor TISE is not supported)");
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
    double lhs_hbar = 0.0;
    p->governed = classify_equation(ctx, p->equation, 0, &terms, &nt, &cap, &nk, &np, &nn, &lhs_hbar);

    /* hbar of kinetic(m) (spec 2.1.8): the global variable hbar */
    Symbol *s = sema_lookup(ctx, "hbar");
    double v; Dim d;
    p->hbar = (s && s->kind == SYM_VAR && s->decl && s->decl->nkids >= 3 &&
               sema_const_real(ctx, s->decl->kids[2], &v, &d)) ? v : 1.0;
    /* hbar of the time derivative i * hbar * ddt(psi) (TDSE / GPE) */
    p->time_hbar = lhs_hbar > 0.0 ? lhs_hbar : p->hbar;

    p->n_terms = nt;
    if (nt > 0) {
        p->terms = sema_alloc(ctx, (size_t)nt * sizeof *p->terms);
        for (int k=0; k<nt; k++) p->terms[k] = terms[k];
    }
    free(terms);
}