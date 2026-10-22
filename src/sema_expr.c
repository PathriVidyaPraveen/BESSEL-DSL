/*
sema_expr.c handles type checking for expressions and built-in
functions, including arithmetic, indexing, and function calls.

Each expression is checked when needed, and its resulting type
is stored on the node. Errors return a common error type so that
the same mistake is not reported multiple times.
*/

#include <string.h>
#include "sema.h"

// Below are helpers common type checks, dimension handling, and error reporting
static const char *ts(const Type *t) {
    static char buf[4][160];
    static int k;
    return type_to_string(t, buf[k++ & 3], 160);
}

static const char *ds(Dim d) {
    static char buf[4][128];
    static int k;
    return dim_to_string(d, buf[k++ & 3], 128);
}

static Type *fail(SemaCtx *ctx, const Node *n) {
    sema_mark_error(ctx, n);
    return type_error();
}

static int bad(const Type *t) { return !t || type_is_error(t); }

// Treating a value, field, or array as a scalar value, preserving its scalar type and dimension
static Type as_value(const Type *t) {
    Type v = *t;
    v.kind = TY_VALUE;
    v.arity = 1;
    v.rank = 0;
    memset(v.shape, 0, sizeof v.shape);
    return v;
}

static int is_num(const Type *t) {
    return t->kind == TY_VALUE && sema_is_numeric_scalar(t->scalar);
}

static int dimless_ok(SemaCtx *ctx, const Type *t) {
    return !ctx->dimensioned || dim_is_zero(t->dim);
}

static int dim_ok(SemaCtx *ctx, const Type *a, const Node *an, const Type *b, const Node *bn) {
    return sema_dim_compatible(ctx, a->dim, an, b->dim, bn);
}

// A literal zero takes the other operand's dimension in addition and subtraction
static Dim pick_dim(const Type *a, const Node *an, const Type *b) {
    return sema_is_zero_literal(an) ? b->dim : a->dim;
}

ScalarKind sema_scalar_from_name(const char *n) {
    if (!n) return SC_NONE;
    if (!strcmp(n, "int"))     return SC_INT;
    if (!strcmp(n, "real"))    return SC_REAL;
    if (!strcmp(n, "complex")) return SC_COMPLEX;
    if (!strcmp(n, "bool"))    return SC_BOOL;
    return SC_NONE;
}

static Type *bad_ops(SemaCtx *ctx, Node *e, const char *op, const char *why,
                     const Type *a, const Type *b) {
    sema_error(ctx, e, "invalid operands to '%s' (%s and %s): %s", op, ts(a), ts(b), why);
    return fail(ctx, e);
}

static Type *dim_mismatch(SemaCtx *ctx, Node *e, const char *what, const Type *a, const Type *b) {
    sema_error(ctx, e, "dimension mismatch in %s: %s vs %s", what, ds(a->dim), ds(b->dim));
    return fail(ctx, e);
}


static Type *fallback_var_type(SemaCtx *ctx, Symbol *s) {
    Node *d = s->decl;
    ScalarKind sc;
    Dim dim = dim_zero();
    Node *dims, *init;
    int shape[TYPE_MAX_RANK] = {0};

    if (!d || d->nkids < 2) return type_error();
    // a parameter has no fixed dimension until the call site is known (needs to be modified)
    if (s->kind == SYM_PARAM && ctx->dimensioned) return type_error();

    sc = sema_scalar_from_name(d->kids[0]->sval);
    dims = d->kids[1];
    init = (d->kind == K_VAR_DECL && d->nkids > 2) ? d->kids[2] : NULL;
    if (init && init->kind != K_EMPTY) {
        Type *it = sema_get_type(ctx, init);
        if (it && type_is_error(it)) return type_error();
        if (it && (it->kind == TY_VALUE || it->kind == TY_ARRAY)) dim = it->dim;
    }
    if (dims->nkids == 0) return type_scalar(ctx, sc, dim);
    for (int k = 0; k < dims->nkids && k < TYPE_MAX_RANK; k++) {
        int64_t v;
        if (sema_const_int(ctx, dims->kids[k], &v) && v > 0) shape[k] = (int)v;
    }
    return type_array(ctx, sc, dim, dims->nkids, shape);
}

static Type *fallback_field_type(SemaCtx *ctx, Symbol *s) {
    Node *d = s->decl;
    int arity = 1;
    ScalarKind sc = SC_COMPLEX;
    if (d && d->nkids >= 2) {
        sc = sema_scalar_from_name(d->kids[0]->sval);
        if (d->kids[1]->nkids > 0 && d->kids[1]->kids[0]->kind == K_INT_LIT)
            arity = (int)d->kids[1]->kids[0]->ival;
    }
    return type_field(ctx, sc, arity, dim_zero());
}

static Type *symbol_type(SemaCtx *ctx, Symbol *s, Node *use) {
    switch (s->kind) {
    case SYM_IMAG_UNIT:
        return type_scalar(ctx, SC_COMPLEX, dim_zero());
    case SYM_EIGENVALUE: {
        Dim d = dim_zero();
        if (ctx->dimensioned) { d.e[0] = 1; d.e[1] = 2; d.e[2] = -2; }
        return type_scalar(ctx, SC_REAL, d);
    }
    case SYM_PAULI:
        return type_operator(ctx, 2, dim_zero());
    case SYM_FUNC:
        sema_error(ctx, use, "function '%s' must be called with arguments", s->name);
        return NULL;
    case SYM_COORD:
        if (s->type) return s->type;
        {
            Dim dim = dim_zero();
            Node *d = s->decl;
            if (d && d->nkids >= 3) {          
                Type *st = sema_get_type(ctx, d->kids[2]);
                if (st && st->kind == TY_VALUE) dim = st->dim;
            }
            return type_scalar(ctx, SC_REAL, dim);
        }
    case SYM_FIELD:
        return s->type ? s->type : fallback_field_type(ctx, s);
    case SYM_OPERATOR:
        return s->type ? s->type : type_operator(ctx, 0, dim_zero());
    case SYM_OBSERVABLE:
        return s->type ? s->type : type_error();
    case SYM_VAR:
    case SYM_PARAM:
        return s->type ? s->type : fallback_var_type(ctx, s);
    }
    return NULL;
}

static Type *check_ident(SemaCtx *ctx, Node *e) {
    Symbol *s = sema_resolve(ctx, e->sval, e);
    Type *t;
    if (!s) return fail(ctx, e);
    t = symbol_type(ctx, s, e);
    return t ? t : fail(ctx, e);
}



static Type *type_pow(SemaCtx *ctx, Node *e, const Type *a, const Type *b, Node *bn, int is_pow_fn) {
    const char *nm = is_pow_fn ? "pow()" : "'^'";
    ScalarKind rs;
    Dim d = dim_zero();

    if (!is_num(a) || !is_num(b)) {
        sema_error(ctx, e, "%s needs numeric operands, got %s and %s", nm, ts(a), ts(b));
        return fail(ctx, e);
    }
    if (b->scalar == SC_COMPLEX) {
        if (!is_pow_fn) {
            sema_error(ctx, e, "the exponent of '^' cannot be complex (use pow)");
            return fail(ctx, e);
        }
        if (!dimless_ok(ctx, a) || !dimless_ok(ctx, b)) {
            sema_error(ctx, e, "pow() with a complex exponent needs dimensionless arguments");
            return fail(ctx, e);
        }
        return type_scalar(ctx, SC_COMPLEX, dim_zero());
    }
    if (!dimless_ok(ctx, b)) {
        sema_error(ctx, e, "the exponent of %s must be dimensionless, got %s", nm, ds(b->dim));
        return fail(ctx, e);
    }
    rs = (a->scalar == SC_COMPLEX) ? SC_COMPLEX : SC_REAL;
    if (ctx->dimensioned && !dim_is_zero(a->dim)) {
        int64_t n;
        if (b->scalar != SC_INT || !sema_const_int(ctx, bn, &n)) {
            sema_error(ctx, e, "the exponent of %s must be a compile-time integer when the base has dimension %s",
                       nm, ds(a->dim));
            return fail(ctx, e);
        }
        d = dim_pow(a->dim, (double)n);
    }
    return type_scalar(ctx, rs, d);
}


// a and b are scalar views (TY_VALUE), used directly for scalars
// and pointwise for fields and arrays via as_value()
static Type *scalar_binop(SemaCtx *ctx, Node *e, const char *op, const Type *a, const Type *b,
                          Node *an, Node *bn) {
    int anum = sema_is_numeric_scalar(a->scalar);
    int bnum = sema_is_numeric_scalar(b->scalar);
    int cx = (a->scalar == SC_COMPLEX || b->scalar == SC_COMPLEX);
    ScalarKind rs;
    int64_t v;

    if (!strcmp(op, "&&") || !strcmp(op, "||")) {
        if (a->scalar == SC_BOOL && b->scalar == SC_BOOL) return type_scalar(ctx, SC_BOOL, dim_zero());
        return bad_ops(ctx, e, op, "both operands must be bool", a, b);
    }
    if (!strcmp(op, "==") || !strcmp(op, "!=")) {
        if (a->scalar == SC_BOOL && b->scalar == SC_BOOL) return type_scalar(ctx, SC_BOOL, dim_zero());
        if (!anum || !bnum) return bad_ops(ctx, e, op, "operands cannot be compared", a, b);
        if (!dim_ok(ctx, a, an, b, bn)) return dim_mismatch(ctx, e, op, a, b);
        return type_scalar(ctx, SC_BOOL, dim_zero());
    }
    if (op[0] == '<' || op[0] == '>') {
        if (!anum || !bnum) return bad_ops(ctx, e, op, "operands must be numbers", a, b);
        if (cx) return bad_ops(ctx, e, op, "ordering comparison is not defined for complex values", a, b);
        if (!dim_ok(ctx, a, an, b, bn)) return dim_mismatch(ctx, e, op, a, b);
        return type_scalar(ctx, SC_BOOL, dim_zero());
    }

    // arithmetic 
    if (!anum || !bnum) return bad_ops(ctx, e, op, "operands must be numbers", a, b);
    rs = sema_promote(a->scalar, b->scalar);
    switch (op[0]) {
    case '+':
    case '-':
        if (!dim_ok(ctx, a, an, b, bn)) return dim_mismatch(ctx, e, op, a, b);
        return type_scalar(ctx, rs, pick_dim(a, an, b));
    case '*':
        return type_scalar(ctx, rs, dim_mul(a->dim, b->dim));
    case '/':                                     // int / int stays int 
        if (rs == SC_INT && sema_const_int(ctx, bn, &v) && v == 0) {
            sema_error(ctx, e, "integer division by zero");
            return fail(ctx, e);
        }
        return type_scalar(ctx, rs, dim_div(a->dim, b->dim));
    case '%':
        if (a->scalar != SC_INT || b->scalar != SC_INT)
            return bad_ops(ctx, e, op, "'%' is only defined for int operands", a, b);
        if (sema_const_int(ctx, bn, &v) && v == 0) {
            sema_error(ctx, e, "modulo by zero");
            return fail(ctx, e);
        }
        return type_scalar(ctx, SC_INT, dim_zero());
    case '^':
        return type_pow(ctx, e, a, b, bn, 0);
    }
    return bad_ops(ctx, e, op, "unknown operator", a, b);
}

static Type *arity_mismatch(SemaCtx *ctx, Node *e, const char *op, int la, int ra) {
    sema_error(ctx, e, "field arity mismatch in '%s': %d vs %d", op, la, ra);
    return fail(ctx, e);
}

// pointwise arithmetic where at least one side is a field 
static Type *field_binop(SemaCtx *ctx, Node *e, const char *op, Type *lt, Type *rt, Node *ln, Node *rn) {
    int lf = (lt->kind == TY_FIELD), rf = (rt->kind == TY_FIELD);
    int la = lf ? lt->arity : 0, ra = rf ? rt->arity : 0, arity;
    Type a, b, *c;

    if (op[0] == '%') return bad_ops(ctx, e, op, "'%' cannot be applied to fields", lt, rt);
    if (op[0] == '^' && rf) return bad_ops(ctx, e, op, "the exponent of '^' must be a scalar value", lt, rt);

    if (op[0] == '+' || op[0] == '-') {
        if (lf && rf && la != ra) return arity_mismatch(ctx, e, op, la, ra);
        arity = lf ? la : ra;
    } else if (op[0] == '^') {
        arity = la;
    } else {                                       
        if (lf && rf && la != ra && la != 1 && ra != 1) return arity_mismatch(ctx, e, op, la, ra);
        arity = la > ra ? la : ra;
    }
    a = as_value(lt);
    b = as_value(rt);
    c = scalar_binop(ctx, e, op, &a, &b, ln, rn);
    if (bad(c)) return fail(ctx, e);
    return type_field(ctx, c->scalar, arity, c->dim);
}

static int shape_eq(int a, int b) { return a == 0 || b == 0 || a == b; }   // 0 = unknown 

// Handles array arithmetic, scalar scaling, matrix products,
// and k x k matrices acting on fields of arity k
static Type *array_binop(SemaCtx *ctx, Node *e, const char *op, Type *lt, Type *rt, Node *ln, Node *rn) {
    int la = (lt->kind == TY_ARRAY), ra = (rt->kind == TY_ARRAY);

    if ((la && !sema_is_numeric_scalar(lt->scalar)) || (ra && !sema_is_numeric_scalar(rt->scalar)))
        return bad_ops(ctx, e, op, "array elements must be numeric", lt, rt);

    switch (op[0]) {
    case '+':
    case '-':
        if (!(la && ra)) return bad_ops(ctx, e, op, "both operands must be arrays", lt, rt);
        if (lt->rank != rt->rank) return bad_ops(ctx, e, op, "array ranks differ", lt, rt);
        for (int k = 0; k < lt->rank; k++)
            if (!shape_eq(lt->shape[k], rt->shape[k]))
                return bad_ops(ctx, e, op, "array shapes differ", lt, rt);
        if (!dim_ok(ctx, lt, ln, rt, rn)) return dim_mismatch(ctx, e, op, lt, rt);
        return type_array(ctx, sema_promote(lt->scalar, rt->scalar), lt->dim, lt->rank, lt->shape);

    case '*':
        if (la != ra) {// array with a non-array 
            const Type *arr = la ? lt : rt, *oth = la ? rt : lt;
            if (oth->kind == TY_VALUE) {
                if (!is_num(oth)) return bad_ops(ctx, e, op, "scale factor must be numeric", lt, rt);
                return type_array(ctx, sema_promote(arr->scalar, oth->scalar),
                                  dim_mul(arr->dim, oth->dim), arr->rank, arr->shape);
            }
            if (la && oth->kind == TY_FIELD) {// matrix acting on components
                if (arr->rank != 2 || !shape_eq(arr->shape[0], arr->shape[1]) ||
                    !shape_eq(arr->shape[1], oth->arity))
                    return bad_ops(ctx, e, op, "a k x k matrix needs a field of arity k", lt, rt);
                return type_field(ctx, sema_promote(arr->scalar, oth->scalar), oth->arity,
                                  dim_mul(arr->dim, oth->dim));
            }
            return bad_ops(ctx, e, op, "unsupported operand combination", lt, rt);
        } else {
            int shape[2];
            if (lt->rank != 2 || (rt->rank != 1 && rt->rank != 2))
                return bad_ops(ctx, e, op, "matrix product needs a rank-2 left operand and a rank-1 or rank-2 right operand", lt, rt);
            if (!shape_eq(lt->shape[1], rt->shape[0]))
                return bad_ops(ctx, e, op, "inner dimensions do not match", lt, rt);
            shape[0] = lt->shape[0];
            shape[1] = (rt->rank == 2) ? rt->shape[1] : 0;
            return type_array(ctx, sema_promote(lt->scalar, rt->scalar), dim_mul(lt->dim, rt->dim),
                              rt->rank, shape);
        }

    case '/':
        if (la && !ra && is_num(rt))
            return type_array(ctx, sema_promote(lt->scalar, rt->scalar), dim_div(lt->dim, rt->dim),
                              lt->rank, lt->shape);
        return bad_ops(ctx, e, op, "an array can only be divided by a scalar", lt, rt);
    }
    return bad_ops(ctx, e, op, "operator is not defined for arrays", lt, rt);
}

static Type *check_binop(SemaCtx *ctx, Node *e) {
    const char *op = e->sval;
    Node *ln, *rn;
    Type *lt, *rt;
    int arith;

    if (e->nkids < 2 || !op) return fail(ctx, e);
    ln = e->kids[0];
    rn = e->kids[1];
    lt = sema_check_expr(ctx, ln);
    rt = sema_check_expr(ctx, rn);
    if (bad(lt) || bad(rt)) return fail(ctx, e);

    arith = !op[1] && strchr("+-*/%^", op[0]) != NULL;

    if (lt->kind == TY_OPERATOR || rt->kind == TY_OPERATOR) {
        Type *r;
        if (!(arith && (op[0] == '+' || op[0] == '-' || op[0] == '*')))
            return bad_ops(ctx, e, op, "operators can only be combined with '+', '-' and '*'", lt, rt);
        r = sema_operator_binop(ctx, e, op, lt, rt);  
        return bad(r) ? fail(ctx, e) : r;
    }
    if (lt->kind == TY_FUNCTION || rt->kind == TY_FUNCTION) return fail(ctx, e);

    if (!arith) {                                              
        if (lt->kind != TY_VALUE || rt->kind != TY_VALUE)
            return bad_ops(ctx, e, op, "operands must be scalar values", lt, rt);
        return scalar_binop(ctx, e, op, lt, rt, ln, rn);
    }
    if (lt->kind == TY_ARRAY || rt->kind == TY_ARRAY) return array_binop(ctx, e, op, lt, rt, ln, rn);
    if (lt->kind == TY_FIELD || rt->kind == TY_FIELD) return field_binop(ctx, e, op, lt, rt, ln, rn);
    return scalar_binop(ctx, e, op, lt, rt, ln, rn);
}


// unary operators and indexing

static Type *check_unop(SemaCtx *ctx, Node *e) {
    const char *op = e->sval;
    Type *t;
    if (e->nkids < 1 || !op) return fail(ctx, e);
    t = sema_check_expr(ctx, e->kids[0]);
    if (bad(t)) return fail(ctx, e);

    if (op[0] == '!') {
        if (t->kind == TY_VALUE && t->scalar == SC_BOOL) return t;
        sema_error(ctx, e, "'!' needs a bool operand, got %s", ts(t));
        return fail(ctx, e);
    }
    if (t->kind == TY_OPERATOR) return t;
    if ((t->kind == TY_VALUE || t->kind == TY_FIELD || t->kind == TY_ARRAY) &&
        sema_is_numeric_scalar(t->scalar))
        return t;
    sema_error(ctx, e, "unary '%s' needs a numeric operand, got %s", op, ts(t));
    return fail(ctx, e);
}

static Type *check_index(SemaCtx *ctx, Node *e) {
    Node *idx;
    Type *bt, *it;
    int64_t v;

    if (e->nkids < 2) return fail(ctx, e);
    idx = e->kids[1];
    bt = sema_check_expr(ctx, e->kids[0]);
    it = sema_check_expr(ctx, idx);
    if (bad(bt)) return fail(ctx, e);

    if (bt->kind == TY_FIELD) {
        sema_error(ctx, e, "cannot index a field (%s); fields are defined over the domain coordinates, not by index", ts(bt));
        return fail(ctx, e);
    }
    if (bt->kind != TY_ARRAY) {
        sema_error(ctx, e, "cannot index a value of type %s", ts(bt));
        return fail(ctx, e);
    }
    if (bad(it)) return fail(ctx, e);
    if (it->kind != TY_VALUE || it->scalar != SC_INT) {
        sema_error(ctx, idx, "array index must be an int, got %s", ts(it));
        return fail(ctx, e);
    }
    if (bt->shape[0] > 0 && sema_const_int(ctx, idx, &v) && (v < 0 || v >= bt->shape[0])) {
        sema_error(ctx, idx, "index %lld is out of bounds for a dimension of size %d",
                   (long long)v, bt->shape[0]);
        return fail(ctx, e);
    }
    if (bt->rank <= 1) return type_scalar(ctx, bt->scalar, bt->dim);
    return type_array(ctx, bt->scalar, bt->dim, bt->rank - 1, bt->shape + 1);
}




static Type *check_init_list(SemaCtx *ctx, Node *e) {
    ScalarKind sc = SC_NONE;
    Dim dim = dim_zero();
    int have_dim = 0, have_inner = 0, inner_rank = 0, failed = 0;
    int inner_shape[TYPE_MAX_RANK] = {0};
    int shape[TYPE_MAX_RANK] = {0}, rank;

    for (int k = 0; k < e->nkids; k++) {
        Node *kid = e->kids[k];
        Type *t = sema_check_expr(ctx, kid);
        ScalarKind merged;
        int kr;
        if (bad(t)) { failed = 1; continue; }
        if (t->kind == TY_VALUE) kr = 0;
        else if (t->kind == TY_ARRAY) kr = t->rank;
        else {
            sema_error(ctx, kid, "initializer element must be a scalar or a nested list, got %s", ts(t));
            failed = 1;
            continue;
        }
        merged = (sc == SC_NONE) ? t->scalar : sema_promote(sc, t->scalar);
        if (merged == SC_NONE) {
            sema_error(ctx, kid, "initializer element of type %s does not match earlier elements", ts(t));
            failed = 1;
            continue;
        }
        sc = merged;
        if (!have_inner) {
            have_inner = 1;
            inner_rank = kr;
            for (int j = 0; j < kr; j++) inner_shape[j] = t->shape[j];
        } else {
            int same = (kr == inner_rank);
            for (int j = 0; same && j < kr; j++) same = shape_eq(inner_shape[j], t->shape[j]);
            if (!same) {
                sema_error(ctx, kid, "initializer list is not rectangular: this element does not have the shape of the earlier ones");
                failed = 1;
                continue;
            }
        }
        if (!sema_is_zero_literal(kid)) {
            if (!have_dim) { dim = t->dim; have_dim = 1; }
            else if (!sema_dim_compatible(ctx, dim, NULL, t->dim, kid)) {
                sema_error(ctx, kid, "dimension mismatch in initializer list: %s vs %s", ds(dim), ds(t->dim));
                failed = 1;
            }
        }
    }
    if (failed || sc == SC_NONE) return fail(ctx, e);
    rank = 1 + inner_rank;
    if (rank > TYPE_MAX_RANK) rank = TYPE_MAX_RANK;
    shape[0] = e->nkids;
    for (int j = 0; j < inner_rank && j + 1 < TYPE_MAX_RANK; j++) shape[j + 1] = inner_shape[j];
    return type_array(ctx, sc, dim, rank, shape);
}


//math built-ins 

typedef enum { F_ABS, F_PART, F_ARG, F_CONJ, F_ROUND, F_SQRT, F_EXPLOG, F_TRANS,
               F_MINMAX, F_ATAN2, F_POW } FnRule;

typedef struct { const char *name; int nargs; FnRule rule; } MathFn;


static const MathFn math_fns[] = {
    { "abs", 1, F_ABS },   { "real", 1, F_PART }, { "imag", 1, F_PART },
    { "arg", 1, F_ARG },   { "conj", 1, F_CONJ },
    { "floor", 1, F_ROUND }, { "ceil", 1, F_ROUND },
    { "sqrt", 1, F_SQRT },
    { "exp", 1, F_EXPLOG }, { "log", 1, F_EXPLOG },
    { "log10", 1, F_TRANS }, { "sin", 1, F_TRANS }, { "cos", 1, F_TRANS }, { "tan", 1, F_TRANS },
    { "asin", 1, F_TRANS }, { "acos", 1, F_TRANS }, { "atan", 1, F_TRANS },
    { "sinh", 1, F_TRANS }, { "cosh", 1, F_TRANS }, { "tanh", 1, F_TRANS },
    { "min", 2, F_MINMAX }, { "max", 2, F_MINMAX },
    { "atan2", 2, F_ATAN2 }, { "pow", 2, F_POW },
};

static const MathFn *find_math(const char *name) {
    for (size_t k = 0; k < sizeof math_fns / sizeof math_fns[0]; k++)
        if (!strcmp(math_fns[k].name, name)) return &math_fns[k];
    return NULL;
}

// a, b are scalar views of the arguments; argn are the argument nodes
static Type *apply_math(SemaCtx *ctx, Node *e, const MathFn *f, const Type *a, const Type *b, Node **argn) {
    const char *nm = f->name;
    int cx = (a->scalar == SC_COMPLEX);

    if (!is_num(a) || (f->nargs == 2 && !is_num(b))) {
        sema_error(ctx, e, "%s() needs numeric arguments, got %s%s%s", nm, ts(a),
                   f->nargs == 2 ? " and " : "", f->nargs == 2 ? ts(b) : "");
        return fail(ctx, e);
    }
    switch (f->rule) {
    case F_ABS:  case F_PART: return type_scalar(ctx, SC_REAL, a->dim);
    case F_ARG:               return type_scalar(ctx, SC_REAL, dim_zero());
    case F_CONJ:              return type_scalar(ctx, SC_COMPLEX, a->dim);
    case F_SQRT:              return type_scalar(ctx, cx ? SC_COMPLEX : SC_REAL, dim_sqrt(a->dim));
    case F_ROUND:
        if (cx) {
            sema_error(ctx, e, "%s() is not defined for complex arguments", nm);
            return fail(ctx, e);
        }
        return type_scalar(ctx, SC_REAL, a->dim);
    case F_EXPLOG:
    case F_TRANS:
        if (f->rule == F_TRANS && cx) {
            sema_error(ctx, e, "%s() is not defined for complex arguments", nm);
            return fail(ctx, e);
        }
        if (!dimless_ok(ctx, a)) {
            sema_error(ctx, e, "the argument of %s() must be dimensionless, got %s", nm, ds(a->dim));
            return fail(ctx, e);
        }
        return type_scalar(ctx, cx ? SC_COMPLEX : SC_REAL, dim_zero());
    case F_MINMAX:
    case F_ATAN2:
        if (cx || b->scalar == SC_COMPLEX) {
            sema_error(ctx, e, "%s() is not defined for complex arguments", nm);
            return fail(ctx, e);
        }
        if (!dim_ok(ctx, a, argn[0], b, argn[1])) {
            sema_error(ctx, e, "dimension mismatch in arguments of %s(): %s vs %s", nm, ds(a->dim), ds(b->dim));
            return fail(ctx, e);
        }
        return type_scalar(ctx, SC_REAL, f->rule == F_ATAN2 ? dim_zero() : pick_dim(a, argn[0], b));
    case F_POW:
        return type_pow(ctx, e, a, b, argn[1], 1);
    }
    return fail(ctx, e);
}


static Type *check_math(SemaCtx *ctx, Node *e, const MathFn *f, Node *args, Type **at, int n) {
    int farity = 0;
    Type v[2], *r;

    if (n != f->nargs) {
        sema_error(ctx, e, "%s() takes %d argument%s, got %d", f->name, f->nargs, f->nargs == 1 ? "" : "s", n);
        return fail(ctx, e);
    }
    memset(v, 0, sizeof v);
    for (int k = 0; k < n; k++) {
        Type *t = at[k];
        if (t->kind == TY_FIELD) {
            if (farity && farity != t->arity) return arity_mismatch(ctx, e, f->name, farity, t->arity);
            farity = t->arity;
        } else if (t->kind != TY_VALUE) {
            sema_error(ctx, args->kids[k], "argument %d of %s() must be a number or a field, got %s",
                       k + 1, f->name, ts(t));
            return fail(ctx, e);
        }
        v[k] = as_value(t);
    }
    r = apply_math(ctx, e, f, &v[0], &v[1], args->kids);
    if (bad(r)) return fail(ctx, e);
    return farity ? type_field(ctx, r->scalar, farity, r->dim) : r;
}



static Type *check_derivative(SemaCtx *ctx, Node *e, const char *name, Type **at, int n) {
    Type *f;
    Dim d;
    if (n != 1) {
        sema_error(ctx, e, "%s() takes 1 argument, got %d", name, n);
        return fail(ctx, e);
    }
    if (!strcmp(name, "ddt") && !ctx->eq_class) {
        sema_error(ctx, e, "ddt() is only allowed inside an equation body");
        return fail(ctx, e);
    }
    f = at[0];
    if (f->kind != TY_FIELD) {
        sema_error(ctx, e, "%s() needs a field argument, got %s", name, ts(f));
        return fail(ctx, e);
    }
    d = f->dim;
    if (ctx->dimensioned) {                       
        if (!strcmp(name, "laplacian"))     d = dim_div(d, dim_pow(dim_base(1), 2));
        else if (!strcmp(name, "gradient")) d = dim_div(d, dim_base(1));
        else                                d = dim_div(d, dim_base(2));
    }
    return type_field(ctx, f->scalar, f->arity, d);
}

static Type *check_integrate(SemaCtx *ctx, Node *e, Type **at, int n) {
    Type *f;
    Dim d;
    if (n != 1) {
        sema_error(ctx, e, "integrate() takes 1 argument, got %d", n);
        return fail(ctx, e);
    }
    f = at[0];
    if (f->kind != TY_FIELD) {
        sema_error(ctx, e, "integrate() needs a field argument, got %s", ts(f));
        return fail(ctx, e);
    }
    if (ctx->domains.n == 0) {
        sema_error(ctx, e, "integrate() needs at least one domain declaration");
        return fail(ctx, e);
    }
    d = f->dim;
    if (ctx->dimensioned) d = dim_mul(d, dim_pow(dim_base(1), (double)ctx->domains.n));   
    return type_scalar(ctx, f->scalar, d);
}


// calls: user functions and declared operators
static Type *check_user_call(SemaCtx *ctx, Node *e, Symbol *s, Node *args, Type **at, int n) {
    Node *fd = s->decl, *params;
    Type *r;
    int ok = 1;

    if (!fd || fd->kind != K_FUNC_DEF || fd->nkids < 3) return fail(ctx, e);
    params = fd->kids[1];
    if (n != params->nkids) {
        sema_error(ctx, e, "function '%s' expects %d argument%s, got %d", s->name,
                   params->nkids, params->nkids == 1 ? "" : "s", n);
        return fail(ctx, e);
    }
    for (int k = 0; k < n; k++) {
        Node *p = params->kids[k], *an = args->kids[k];
        ScalarKind ps = sema_scalar_from_name(p->kids[0]->sval);
        int prank = p->kids[1]->nkids;
        Type *t = at[k];

        if (prank == 0) {
            if (t->kind == TY_FIELD) {
                sema_error(ctx, an, "argument %d of '%s' is a field; functions take only scalars and arrays",
                           k + 1, s->name);
                ok = 0;
            } else if (t->kind != TY_VALUE || !sema_can_promote(t->scalar, ps)) {
                sema_error(ctx, an, "argument %d of '%s' must be %s, got %s", k + 1, s->name,
                           scalar_name(ps), ts(t));
                ok = 0;
            }
        } else if (t->kind != TY_ARRAY || t->rank != prank || t->scalar != ps) {
            sema_error(ctx, an, "argument %d of '%s' must be a %s array of rank %d, got %s", k + 1,
                       s->name, scalar_name(ps), prank, ts(t));
            ok = 0;
        } else {
            for (int j = 0; j < prank; j++) {
                int64_t pv;
                if (t->shape[j] > 0 && sema_const_int(ctx, p->kids[1]->kids[j], &pv) &&
                    pv > 0 && pv != t->shape[j]) {
                    sema_error(ctx, an, "argument %d of '%s': dimension %d has size %d, expected %lld",
                               k + 1, s->name, j + 1, t->shape[j], (long long)pv);
                    ok = 0;
                }
            }
        }
    }
    if (!ok) return fail(ctx, e);
    r = sema_check_user_call(ctx, fd, at, n, e);               
    return bad(r) ? fail(ctx, e) : r;
}

// H(psi): a declared operator (or sigma_x/y/z) applied to a field 
static Type *check_op_apply(SemaCtx *ctx, Node *e, Symbol *s, Node *args, Type **at, int n) {
    Type *ot = symbol_type(ctx, s, e), *ft;
    if (bad(ot)) return fail(ctx, e);
    if (n != 1) {
        sema_error(ctx, e, "operator '%s' is applied to exactly one field, got %d arguments", s->name, n);
        return fail(ctx, e);
    }
    ft = at[0];
    if (ft->kind != TY_FIELD) {
        sema_error(ctx, args->kids[0], "operator '%s' can only be applied to a field, got %s", s->name, ts(ft));
        return fail(ctx, e);
    }
    if (ot->kind != TY_OPERATOR) return fail(ctx, e);
    if (ot->arity > 0 && ot->arity != ft->arity) {
        sema_error(ctx, e, "operator '%s' expects arity %d, field has arity %d", s->name, ot->arity, ft->arity);
        return fail(ctx, e);
    }
    return type_field(ctx, SC_COMPLEX, ft->arity, dim_mul(ot->dim, ft->dim));
}

static Type *check_call(SemaCtx *ctx, Node *e) {
    const char *name = e->sval;
    Node *args = e->nkids > 0 ? e->kids[0] : NULL;
    int n = args ? args->nkids : 0, any_bad = 0;
    Type *stackbuf[8], **at;
    const MathFn *mf;
    Symbol *s;

    if (!name || !args) return fail(ctx, e);
    at = (n <= 8) ? stackbuf : sema_alloc(ctx, (size_t)n * sizeof *at);
    for (int k = 0; k < n; k++) {
        at[k] = sema_check_expr(ctx, args->kids[k]);
        if (bad(at[k])) any_bad = 1;
    }

    if ((mf = find_math(name)) != NULL)
        return any_bad ? fail(ctx, e) : check_math(ctx, e, mf, args, at, n);
    if (!strcmp(name, "laplacian") || !strcmp(name, "gradient") || !strcmp(name, "ddt"))
        return any_bad ? fail(ctx, e) : check_derivative(ctx, e, name, at, n);
    if (!strcmp(name, "integrate"))
        return any_bad ? fail(ctx, e) : check_integrate(ctx, e, at, n);
    if (sema_is_builtin_call(name)) {            // kinetic, potential, momentum, position, ... 
        Type *r;
        if (any_bad) return fail(ctx, e);
        r = sema_check_operator_builtin(ctx, e, at, n);       
        return bad(r) ? fail(ctx, e) : r;
    }

    s = sema_resolve(ctx, name, e);
    if (!s || any_bad) return fail(ctx, e);
    switch (s->kind) {
    case SYM_FUNC:                    return check_user_call(ctx, e, s, args, at, n);
    case SYM_OPERATOR: case SYM_PAULI: return check_op_apply(ctx, e, s, args, at, n);
    default:
        sema_error(ctx, e, "'%s' is a %s, not a function or operator", name, sema_symkind_name(s->kind));
        return fail(ctx, e);
    }
}


static Type *check_inner(SemaCtx *ctx, Node *e) {
    switch (e->kind) {
    case K_INT_LIT:  return type_scalar(ctx, SC_INT,  dim_zero());
    case K_REAL_LIT: return type_scalar(ctx, SC_REAL, dim_zero());
    case K_BOOL_LIT: return type_scalar(ctx, SC_BOOL, dim_zero());
    case K_CONST:    return sema_check_const(ctx, e);
    case K_ANNOT:    return sema_check_annot(ctx, e);
    case K_IDENT:    return check_ident(ctx, e);
    case K_UNOP:     return check_unop(ctx, e);
    case K_BINOP:    return check_binop(ctx, e);
    case K_INDEX:    return check_index(ctx, e);
    case K_CALL:     return check_call(ctx, e);
    case K_INIT_LIST: return check_init_list(ctx, e);

    case K_EMPTY:          // absent optional part
    case K_STRING_LIT:     // only valid as a print argument 
    case K_UNIT:           // unit expressions are evaluated by sema_eval_unit 
        return NULL;

    default:              
        for (int k = 0; k < e->nkids; k++) sema_check_expr(ctx, e->kids[k]);
        return NULL;
    }
}

Type *sema_check_expr(SemaCtx *ctx, Node *e) {
    Type *t;
    if (!e) return NULL;
    t = check_inner(ctx, e);
    if (t) sema_set_type(ctx, e, t);
    return t;
}