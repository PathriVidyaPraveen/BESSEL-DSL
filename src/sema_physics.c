/* sema_phys.c : Person 5 - physics declarations and program-level checks.
 *
 * Provides the functions declared in sema.h:
 *   phys_check_domain, phys_check_field, phys_check_initial,
 *   phys_check_boundary, phys_check_evolve, phys_check_symmetry,
 *   phys_program_checks (pass 3), phys_record_fill_grid.
 */
#include <math.h>
#include <string.h>
#include <stdint.h>

#include "sema.h"

/* ======================================================================
 * AST LAYOUT ASSUMPTIONS (verify against ast_phys.h / bessel_parser.y)
 *
 *  K_DOMAIN    sval = axis name; kids[0]=lo, kids[1]=hi, kids[2]=step
 *  K_FIELD     sval = name; K_TYPE kid (sval = scalar); K_DIM_LIST kid
 *              whose kids[0] is the K_INT_LIT arity (same as sema.c)
 *  K_INITIAL   sval = field name; kids[0] = list of axis identifiers
 *              (name in ->sval), last kid = value expression
 *  K_BOUNDARY  sval = field name; kids[0] = clause node
 *              K_BND_PERIODIC (no kids) | K_BND_DIRICHLET (kids[0]=value)
 *              | K_BND_ABSORB (kids = argument nodes, sval "width"/"strength",
 *                kids[0] of each = value expression)
 *  K_EVOLVE    sval = field name; kids[0]=from, kids[1]=to, kids[2]=step
 *  K_SYMMETRY  sval = field name
 * ====================================================================== */

#define REL_TOL 1e-9

/* ---------- small helpers ---------- */

static const char *nm(const Node *n) { return n->sval ? n->sval : n->name; }

static Dim dim_L(void) { return dim_base(1); }
static Dim dim_T(void) { return dim_base(2); }
static Dim dim_energy(void) {          /* M L^2 T^-2 */
    return dim_div(dim_mul(dim_base(0), dim_pow(dim_base(1), 2.0)),
                   dim_pow(dim_base(2), 2.0));
}

/* span/step must be a whole number within 1e-9 relative tolerance */
static int whole_steps(double span, double step, long *m) {
    double q = span / step;
    double r = floor(q + 0.5);
    double scale = fabs(q) > 1.0 ? fabs(q) : 1.0;
    if (fabs(q - r) > REL_TOL * scale) return 0;
    *m = (long)r;
    return 1;
}

/* a literal 0 matches any dimension */
static int dim_ok(const Node *n, Dim have, Dim want) {
    return dim_eq(have, want) || sema_is_zero_literal(n);
}

/* Type-check e, then require a real scalar compile-time constant.
 * Reports errors; returns 1 on success. */
static int phys_const(SemaCtx *ctx, Node *e, const char *what,
                      double *v, Dim *d) {
    Type *t = sema_check_expr(ctx, e);
    if (!t || type_is_error(t)) return 0;
    if (t->kind != TY_VALUE || (t->scalar != SC_INT && t->scalar != SC_REAL)) {
        sema_error(ctx, e, "%s must be a real scalar", what);
        return 0;
    }
    if (!sema_const_real(ctx, e, v, d)) {
        sema_error(ctx, e, "%s must be a compile-time constant", what);
        return 0;
    }
    return 1;
}

/* silent re-evaluation of something already checked */
static int quiet_const(SemaCtx *ctx, Node *e, double *v, Dim *d) {
    return e && sema_const_real(ctx, e, v, d);
}

static Symbol *lookup_field(SemaCtx *ctx, Node *at, const char *name,
                            const char *what) {
    Symbol *s = name ? sema_lookup(ctx, name) : NULL;
    if (!s || s->kind != SYM_FIELD) {
        sema_error(ctx, at, "%s names '%s', which is not a declared field",
                   what, name ? name : "?");
        return NULL;
    }
    return s;
}

static Node *find_named(const NodeList *l, const char *name) {
    for (int k = 0; k < l->n; k++)
        if (l->items[k]->sval && name && !strcmp(l->items[k]->sval, name))
            return l->items[k];
    return NULL;
}

static Node *bnd_clause(const Node *b) { return b->nkids ? b->kids[0] : NULL; }

static Node *absorb_arg(const Node *clause, const char *which) {
    for (int k = 0; k < clause->nkids; k++)
        if (!strcmp(nm(clause->kids[k]), which)) return clause->kids[k];
    return NULL;
}

/* ======================================================================
 * domain
 * ====================================================================== */

Type *phys_check_domain(SemaCtx *ctx, Node *d) {
    const char *name = d->sval;

    if (name && (!strcmp(name, "t") || !strcmp(name, "time"))) {
        sema_error(ctx, d, "an axis cannot be named '%s' (reserved)", name);
        return type_error();
    }
    if (d->nkids < 3) {
        sema_error(ctx, d, "axis '%s' needs lower bound, upper bound and step",
                   name ? name : "?");
        return type_error();
    }

    double v[3]; Dim dm[3];
    static const char *what[3] = { "lower bound", "upper bound", "step" };
    int ok = 1;
    for (int k = 0; k < 3; k++)
        ok &= phys_const(ctx, d->kids[k], what[k], &v[k], &dm[k]);
    if (!ok) return type_error();

    double a = v[0], b = v[1], s = v[2];

    /* bounds and step share one dimension (a literal 0 is excepted) */
    int same = dim_ok(d->kids[0], dm[0], dm[2]) && dim_ok(d->kids[1], dm[1], dm[2]);
    if (!same && !sema_is_zero_literal(d->kids[2]))
        same = 0;
    if (!same) {
        char b1[96], b2[96];
        sema_error(ctx, d, "axis '%s': bounds and step must have the same "
                   "dimension (got %s and %s)", name,
                   dim_to_string(dm[0], b1, sizeof b1),
                   dim_to_string(dm[2], b2, sizeof b2));
        return type_error();
    }
    if (!(a < b)) {
        sema_error(ctx, d, "axis '%s': lower bound must be below upper bound", name);
        return type_error();
    }
    if (!(s > 0.0)) {
        sema_error(ctx, d, "axis '%s': step must be positive", name);
        return type_error();
    }
    long m;
    if (!whole_steps(b - a, s, &m)) {
        sema_error(ctx, d, "axis '%s': (b - a)/step = %g is not a whole number",
                   name, (b - a) / s);
        return type_error();
    }
    /* coordinates are real scalars carrying the axis dimension */
    return type_scalar(ctx, SC_REAL, dm[2]);
}

/* ======================================================================
 * field
 * ====================================================================== */

Type *phys_check_field(SemaCtx *ctx, Node *f) {
    const Node *tn = NULL, *dl = NULL;
    for (int k = 0; k < f->nkids; k++) {
        if (f->kids[k]->kind == K_TYPE)     tn = f->kids[k];
        if (f->kids[k]->kind == K_DIM_LIST) dl = f->kids[k];
    }
    ScalarKind sc = tn ? sema_scalar_from_name(tn->sval) : SC_NONE;
    if (!sema_is_numeric_scalar(sc)) {
        sema_error(ctx, f, "field '%s': element type must be int, real or complex",
                   f->sval);
        return type_error();
    }
    int arity = 1;
    if (dl && dl->nkids > 0) {
        if (dl->kids[0]->kind != K_INT_LIT) {
            sema_error(ctx, dl->kids[0], "field '%s': arity must be an integer literal",
                       f->sval);
            return type_error();
        }
        arity = (int)dl->kids[0]->ival;
    }
    if (arity < 1) {
        sema_error(ctx, f, "field '%s': arity must be at least 1", f->sval);
        return type_error();
    }
    return type_field(ctx, sc, arity, dim_zero());
}

/* ======================================================================
 * initial
 * ====================================================================== */

void phys_check_initial(SemaCtx *ctx, Node *in) {
    Symbol *f = lookup_field(ctx, in, in->sval, "initial");
    if (!f) return;
    if (f->has_initial) {
        sema_error(ctx, in, "field '%s' already has an initial", in->sval);
        return;
    }
    f->has_initial = 1;   /* set early so one mistake does not cascade */

    if (in->nkids < 2) {
        sema_error(ctx, in, "initial for '%s' needs arguments and a value", in->sval);
        return;
    }
    Node *args = in->kids[0];
    Node *expr = in->kids[in->nkids - 1];

    /* arguments are exactly the spatial axes, in declaration order */
    int bad = 0;
    if (args->nkids != ctx->domains.n) {
        sema_error(ctx, args, "initial for '%s' must take exactly the %d spatial "
                   "axes, got %d", in->sval, ctx->domains.n, args->nkids);
        bad = 1;
    } else {
        for (int k = 0; k < args->nkids; k++) {
            const char *want = ctx->domains.items[k]->sval;
            if (!nm(args->kids[k]) || strcmp(nm(args->kids[k]), want)) {
                sema_error(ctx, args->kids[k],
                           "initial argument %d must be axis '%s' (declaration order)",
                           k + 1, want);
                bad = 1;
            }
        }
    }

    Type *t = sema_check_expr(ctx, expr);
    if (!t || type_is_error(t) || bad || !f->type || type_is_error(f->type)) return;

    int arity;
    if (t->kind == TY_VALUE) arity = 1;
    else if (t->kind == TY_ARRAY && t->rank == 1) arity = t->shape[0];
    else {
        sema_error(ctx, expr, "initial for '%s' must be a value of the field's type",
                   in->sval);
        return;
    }
    if (!sema_is_numeric_scalar(t->scalar) || !sema_can_promote(t->scalar, f->type->scalar)) {
        sema_error(ctx, expr, "initial for '%s': element type %s does not match field type %s",
                   in->sval, scalar_name(t->scalar), scalar_name(f->type->scalar));
        return;
    }
    if (arity != f->type->arity) {
        sema_error(ctx, expr, "initial for '%s' has arity %d, field has arity %d",
                   in->sval, arity, f->type->arity);
        return;
    }
    f->type->dim = t->dim;     /* the initial sets the field's dimension */
}

/* ======================================================================
 * boundary
 * ====================================================================== */

void phys_check_boundary(SemaCtx *ctx, Node *b) {
    if (!lookup_field(ctx, b, b->sval, "boundary")) return;
    Node *c = bnd_clause(b);
    if (!c) { sema_error(ctx, b, "boundary for '%s' has no condition", b->sval); return; }

    double v; Dim d;
    switch (c->kind) {
    case K_BND_PERIODIC:
        break;

    case K_BND_DIRICHLET:
        if (c->nkids < 1) { sema_error(ctx, c, "dirichlet needs a value"); break; }
        /* constant scalar; its dimension is checked in pass 3, once every
           initial (which sets the field's dimension) has been seen */
        phys_const(ctx, c->kids[0], "dirichlet value", &v, &d);
        break;

    case K_BND_ABSORB: {
        int nw = 0, ns = 0;
        for (int k = 0; k < c->nkids; k++) {
            Node *arg = c->kids[k];
            const char *an = nm(arg);
            int is_w = !strcmp(an, "width"), is_s = !strcmp(an, "strength");
            if (!is_w && !is_s) {
                sema_error(ctx, arg, "absorbing: unknown argument '%s'", an);
                continue;
            }
            if ((is_w && nw++) || (is_s && ns++)) {
                sema_error(ctx, arg, "absorbing: '%s' given more than once", an);
                continue;
            }
            if (arg->nkids < 1) { sema_error(ctx, arg, "absorbing: '%s' needs a value", an); continue; }
            if (!phys_const(ctx, arg->kids[0], is_w ? "absorbing width" : "absorbing strength", &v, &d))
                continue;
            if (ctx->dimensioned) {
                Dim want = is_w ? dim_L() : dim_energy();
                if (!dim_eq(d, want)) {
                    char b1[96], b2[96];
                    sema_error(ctx, arg->kids[0], "absorbing %s must have dimension %s, got %s",
                               an, dim_to_string(want, b1, sizeof b1),
                               dim_to_string(d, b2, sizeof b2));
                    continue;
                }
            }
            if (!(v > 0.0))
                sema_error(ctx, arg, "absorbing %s must be positive", an);
        }
        if (!nw) sema_error(ctx, c, "absorbing requires 'width'");
        if (!ns) sema_error(ctx, c, "absorbing requires 'strength'");
        break;
    }
    default:
        sema_error(ctx, c, "unknown boundary condition");
    }
}

/* ======================================================================
 * evolve
 * ====================================================================== */

void phys_check_evolve(SemaCtx *ctx, Node *e) {
    lookup_field(ctx, e, e->sval, "evolve");
    if (e->nkids < 3) {
        sema_error(ctx, e, "evolve needs from, to and step");
        return;
    }
    static const char *what[3] = { "evolve 'from'", "evolve 'to'", "evolve 'step'" };
    double v[3]; Dim dm[3]; int ok = 1;
    for (int k = 0; k < 3; k++) {
        if (!phys_const(ctx, e->kids[k], what[k], &v[k], &dm[k])) { ok = 0; continue; }
        if (ctx->dimensioned && !dim_ok(e->kids[k], dm[k], dim_T())) {
            char buf[96];
            sema_error(ctx, e->kids[k], "%s must have the time dimension, got %s",
                       what[k], dim_to_string(dm[k], buf, sizeof buf));
            ok = 0;
        }
    }
    if (!ok) return;
    if (!(v[0] < v[1])) { sema_error(ctx, e, "evolve: 'from' must be less than 'to'"); return; }
    if (!(v[2] > 0.0))  { sema_error(ctx, e, "evolve: step must be positive"); return; }
    long m;
    if (!whole_steps(v[1] - v[0], v[2], &m))
        sema_error(ctx, e, "evolve: (to - from)/step = %g is not a whole number",
                   (v[1] - v[0]) / v[2]);
}

/* ======================================================================
 * symmetry (advisory: only the name is checked)
 * ====================================================================== */

void phys_check_symmetry(SemaCtx *ctx, Node *s) {
    lookup_field(ctx, s, s->sval, "symmetry");
}

/* ======================================================================
 * pass 3
 * ====================================================================== */

static const char *solved_field(SemaCtx *ctx) {
    /* TDSE/GPE: the evolve names the governed field */
    if (ctx->evolves.n == 1 && ctx->evolves.items[0]->sval)
        return ctx->evolves.items[0]->sval;
    /* otherwise: the only declared field, if there is exactly one */
    if (ctx->fields.n == 1)
        return ctx->fields.items[0]->sval;
    return NULL;
}

static int before(const Node *a, const Node *b) {
    return a->line < b->line || (a->line == b->line && a->column < b->column);
}

/* record the earliest use of every field below n */
static void collect_uses(SemaCtx *ctx, Node *n, Node **first) {
    Symbol *s = sema_get_symbol(ctx, n);
    if (s && s->kind == SYM_FIELD) {
        for (int k = 0; k < ctx->fields.n; k++)
            if (!strcmp(ctx->fields.items[k]->sval, s->name)) {
                if (!first[k] || before(n, first[k])) first[k] = n;
                break;
            }
    }
    for (int k = 0; k < n->nkids; k++) collect_uses(ctx, n->kids[k], first);
}

static double shortest_domain(SemaCtx *ctx) {
    double best = INFINITY;
    for (int k = 0; k < ctx->domains.n; k++) {
        Node *d = ctx->domains.items[k];
        double a, b; Dim da, db;
        if (d->nkids >= 2 && quiet_const(ctx, d->kids[0], &a, &da)
                          && quiet_const(ctx, d->kids[1], &b, &db) && b - a < best)
            best = b - a;
    }
    return best;
}

void phys_program_checks(SemaCtx *ctx) {
    Node *root = ctx->root;

    /* exactly one equation */
    if (ctx->equations.n != 1)
        sema_error(ctx, ctx->equations.n > 1 ? ctx->equations.items[1] : root,
                   "program must contain exactly one equation (found %d)",
                   ctx->equations.n);
    const char *cls = ctx->equations.n ? ctx->equations.items[0]->sval : NULL;
    int tise = cls && !strcmp(cls, "TISE");
    const char *solved = solved_field(ctx);

    /* evolve rules */
    if (tise) {
        for (int k = 0; k < ctx->evolves.n; k++)
            sema_error(ctx, ctx->evolves.items[k], "a TISE program must not have an evolve");
    } else if (cls) {
        if (ctx->evolves.n != 1)
            sema_error(ctx, ctx->evolves.n > 1 ? ctx->evolves.items[1] : root,
                       "%s program needs exactly one evolve (found %d)", cls,
                       ctx->evolves.n);
        else if (solved && ctx->evolves.items[0]->sval &&
                 strcmp(ctx->evolves.items[0]->sval, solved))
            sema_error(ctx, ctx->evolves.items[0],
                       "evolve must name the governed field '%s'", solved);
    }

    /* exactly one boundary for the solved field + class-dependent rules */
    if (solved) {
        int n = 0;
        Node *bn = NULL;
        for (int k = 0; k < ctx->boundaries.n; k++)
            if (ctx->boundaries.items[k]->sval &&
                !strcmp(ctx->boundaries.items[k]->sval, solved)) { n++; bn = ctx->boundaries.items[k]; }
        if (n != 1)
            sema_error(ctx, n ? bn : root,
                       "need exactly one boundary for field '%s' (found %d)", solved, n);
        else if (tise) {
            Node *c = bnd_clause(bn);
            if (c && c->kind == K_BND_ABSORB)
                sema_error(ctx, bn, "absorbing boundary is not allowed in a TISE program");
            else if (c && c->kind == K_BND_DIRICHLET && c->nkids) {
                double v; Dim d;
                if (quiet_const(ctx, c->kids[0], &v, &d) && v != 0.0)
                    sema_error(ctx, c->kids[0], "TISE dirichlet value must be 0");
            }
        }
    }

    /* per-boundary checks that need the whole program */
    for (int k = 0; k < ctx->boundaries.n; k++) {
        Node *b = ctx->boundaries.items[k];
        Node *c = bnd_clause(b);
        Symbol *f = b->sval ? sema_lookup(ctx, b->sval) : NULL;
        if (!c || !f || f->kind != SYM_FIELD) continue;

        if (c->kind == K_BND_DIRICHLET && c->nkids && ctx->dimensioned && f->has_initial) {
            double v; Dim d;
            if (quiet_const(ctx, c->kids[0], &v, &d) && f->type &&
                !dim_ok(c->kids[0], d, f->type->dim)) {
                char b1[96], b2[96];
                sema_error(ctx, c->kids[0], "dirichlet value has dimension %s, field '%s' has %s",
                           dim_to_string(d, b1, sizeof b1), b->sval,
                           dim_to_string(f->type->dim, b2, sizeof b2));
            }
        }
        if (c->kind == K_BND_ABSORB) {
            Node *w = absorb_arg(c, "width");
            double v; Dim d;
            double half = shortest_domain(ctx) / 2.0;
            if (w && w->nkids && quiet_const(ctx, w->kids[0], &v, &d) && v > 0.0 &&
                isfinite(half) && !(v < half))
                sema_error(ctx, w, "absorbing width %g must be less than half the "
                           "shortest domain (%g)", v, half);
        }
    }

    /* initial rules: first use of every field in equation / operator /
       observable / evolve */
    int nf = ctx->fields.n;
    if (nf == 0) return;
    Node **first = sema_alloc(ctx, (size_t)nf * sizeof *first);
    memset(first, 0, (size_t)nf * sizeof *first);

    NodeList *lists[] = { &ctx->equations, &ctx->operators, &ctx->observables };
    for (size_t L = 0; L < sizeof lists / sizeof lists[0]; L++)
        for (int k = 0; k < lists[L]->n; k++)
            collect_uses(ctx, lists[L]->items[k], first);
    for (int k = 0; k < ctx->evolves.n; k++) {
        Node *e = ctx->evolves.items[k];
        for (int j = 0; j < nf; j++)
            if (e->sval && !strcmp(ctx->fields.items[j]->sval, e->sval))
                if (!first[j] || before(e, first[j])) first[j] = e;
    }

    for (int j = 0; j < nf; j++) {
        const char *fname = ctx->fields.items[j]->sval;
        Node *init = find_named(&ctx->initials, fname);
        int is_tise_solved = tise && solved && !strcmp(fname, solved);

        if (is_tise_solved) {
            if (init)
                sema_error(ctx, init, "TISE field '%s' must not have an initial", fname);
            continue;
        }
        if (!first[j]) continue;                 /* never used: no initial needed */
        if (!init)
            sema_error(ctx, first[j], "field '%s' is used but has no initial", fname);
        else if (before(first[j], init))
            sema_error(ctx, first[j], "field '%s' is used before its initial", fname);
    }
}

/* ======================================================================
 * program record: grid, time, boundary values
 * ====================================================================== */

void phys_record_fill_grid(SemaCtx *ctx, SemProgram *p) {
    int periodic = p->boundary.kind == SEM_BND_PERIODIC;

    for (int k = 0; k < p->n_axes; k++) {
        Node *d = p->axes[k].decl;
        double a = 0, b = 0, s = 0; Dim dm;
        if (d->nkids >= 3 && quiet_const(ctx, d->kids[0], &a, &dm)
                          && quiet_const(ctx, d->kids[1], &b, &dm)
                          && quiet_const(ctx, d->kids[2], &s, &dm)) {
            long m = 0;
            whole_steps(b - a, s, &m);
            p->axes[k].lo = a;
            p->axes[k].hi = b;
            p->axes[k].step = s;
            p->axes[k].npoints = periodic ? m : m + 1;   /* periodic: b == a */
        }
    }

    if (p->has_time && p->evolve && p->evolve->nkids >= 3) {
        double t0 = 0, t1 = 0, dt = 0; Dim dm;
        if (quiet_const(ctx, p->evolve->kids[0], &t0, &dm)
         && quiet_const(ctx, p->evolve->kids[1], &t1, &dm)
         && quiet_const(ctx, p->evolve->kids[2], &dt, &dm)) {
            long n = 0;
            whole_steps(t1 - t0, dt, &n);
            p->t0 = t0; p->t1 = t1; p->dt = dt; p->nsteps = n;
        }
    }

    Node *c = p->boundary.decl ? bnd_clause(p->boundary.decl) : NULL;
    if (c) {
        double v; Dim dm;
        if (c->kind == K_BND_DIRICHLET) {
            if (c->nkids && quiet_const(ctx, c->kids[0], &v, &dm)) p->boundary.value = v;
        } else if (c->kind == K_BND_ABSORB) {
            Node *w = absorb_arg(c, "width"), *s = absorb_arg(c, "strength");
            if (w && w->nkids && quiet_const(ctx, w->kids[0], &v, &dm)) p->boundary.width = v;
            if (s && s->nkids && quiet_const(ctx, s->kids[0], &v, &dm)) p->boundary.strength = v;
        }
    }
}