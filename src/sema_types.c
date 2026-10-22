#include <stdarg.h>
#include "sema.h"
#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DIM_EPS 1e-9

Dim dim_zero(void) { Dim d; memset(&d, 0, sizeof d); return d; }

Dim dim_base(int idx) {
    Dim d = dim_zero();
    if (idx >= 0 && idx < DIM_N) d.e[idx] = 1.0;
    return d;
}

int dim_is_zero(Dim d) {
    for (int k = 0; k < DIM_N; k++) if (fabs(d.e[k]) > DIM_EPS) return 0;
    return 1;
}

int dim_eq(Dim a, Dim b) {
    for (int k = 0; k < DIM_N; k++) if (fabs(a.e[k] - b.e[k]) > DIM_EPS) return 0;
    return 1;
}

Dim dim_mul(Dim a, Dim b) { Dim r; for (int k = 0; k < DIM_N; k++) r.e[k] = a.e[k] + b.e[k]; return r; }
Dim dim_div(Dim a, Dim b) { Dim r; for (int k = 0; k < DIM_N; k++) r.e[k] = a.e[k] - b.e[k]; return r; }
Dim dim_pow(Dim a, double n) { Dim r; for (int k = 0; k < DIM_N; k++) r.e[k] = a.e[k] * n; return r; }
Dim dim_sqrt(Dim a) { return dim_pow(a, 0.5); }

static void app(char *buf, size_t size, size_t *pos, const char *fmt, ...) {
    va_list ap;
    if (*pos >= size) return;
    va_start(ap, fmt);
    int w = vsnprintf(buf + *pos, size - *pos, fmt, ap);
    va_end(ap);
    if (w > 0) *pos += (size_t)w;
}

const char *dim_to_string(Dim d, char *buf, size_t size) {
    static const char *const base[DIM_N] = { "M", "L", "T", "I", "Theta", "N", "J" };
    size_t pos = 0;
    int any = 0;
    if (size == 0) return buf;
    buf[0] = '\0';
    app(buf, size, &pos, "[");
    for (int k = 0; k < DIM_N; k++) {
        if (fabs(d.e[k]) <= DIM_EPS) continue;
        app(buf, size, &pos, "%s%s^%g", any ? " " : "", base[k], d.e[k]);
        any = 1;
    }
    if (!any) app(buf, size, &pos, "1");
    app(buf, size, &pos, "]");
    return buf;
}

static Type err_type = { TY_ERROR, SC_NONE, 0, {{0}}, 0, {0} };

Type *type_error(void) { return &err_type; }
int type_is_error(const Type *t) { return t && t->kind == TY_ERROR; }

static Type *type_new(SemaCtx *ctx, TypeKind k, ScalarKind s, int arity, Dim d) {
    Type *t = sema_alloc(ctx, sizeof *t);
    t->kind = k; t->scalar = s; t->arity = arity; t->dim = d;
    return t;
}

Type *type_scalar(SemaCtx *ctx, ScalarKind s, Dim d) { return type_new(ctx, TY_VALUE, s, 1, d); }
Type *type_field(SemaCtx *ctx, ScalarKind s, int arity, Dim d) { return type_new(ctx, TY_FIELD, s, arity, d); }
Type *type_operator(SemaCtx *ctx, int arity, Dim d) { return type_new(ctx, TY_OPERATOR, SC_COMPLEX, arity, d); }
Type *type_function(SemaCtx *ctx, ScalarKind ret, int nparams) {
    return type_new(ctx, TY_FUNCTION, ret, nparams, dim_zero());
}
Type *type_array(SemaCtx *ctx, ScalarKind s, Dim d, int rank, const int *shape) {
    Type *t = type_new(ctx, TY_ARRAY, s, 1, d);
    if (rank > TYPE_MAX_RANK) rank = TYPE_MAX_RANK;
    t->rank = rank;
    for (int k = 0; k < rank; k++) t->shape[k] = shape ? shape[k] : 0;
    return t;
}

const char *scalar_name(ScalarKind s) {
    switch (s) {
    case SC_INT: return "int";
    case SC_REAL: return "real";
    case SC_COMPLEX: return "complex";
    case SC_BOOL: return "bool";
    default: return "?";
    }
}

int type_equal(const Type *a, const Type *b) {
    if (a == b) return 1;
    if (!a || !b) return 0;
    if (a->kind != b->kind || a->scalar != b->scalar || a->arity != b->arity) return 0;
    if (a->rank != b->rank) return 0;
    for (int k = 0; k < a->rank; k++) if (a->shape[k] != b->shape[k]) return 0;
    return dim_eq(a->dim, b->dim);
}

const char *type_to_string(const Type *t, char *buf, size_t size) {
    size_t pos = 0;
    char db[128];
    if (size == 0) return buf;
    buf[0] = '\0';
    if (!t) { app(buf, size, &pos, "?"); return buf; }
    switch (t->kind) {
    case TY_ERROR:  app(buf, size, &pos, "<error>"); break;
    case TY_VALUE:  app(buf, size, &pos, "%s", scalar_name(t->scalar)); break;
    case TY_ARRAY:
        app(buf, size, &pos, "%s", scalar_name(t->scalar));
        for (int k = 0; k < t->rank; k++) app(buf, size, &pos, "[%d]", t->shape[k]);
        break;
    case TY_FIELD:
        app(buf, size, &pos, "field %s", scalar_name(t->scalar));
        if (t->arity > 1) app(buf, size, &pos, "[%d]", t->arity);
        break;
    case TY_OPERATOR:
        if (t->arity > 0) app(buf, size, &pos, "operator(arity %d)", t->arity);
        else app(buf, size, &pos, "operator(any arity)");
        break;
    case TY_FUNCTION:
        app(buf, size, &pos, "function(%d params) -> %s", t->arity, scalar_name(t->scalar));
        break;
    }
    if (t->kind != TY_ERROR && t->kind != TY_FUNCTION && !dim_is_zero(t->dim))
        app(buf, size, &pos, " %s", dim_to_string(t->dim, db, sizeof db));
    return buf;
}


int sema_type_field_info(const Type *t, const char **scalar, int *arity, double dim[7]) {
    if (!t || t->kind != TY_FIELD) return 0;
    *scalar = scalar_name(t->scalar);
    *arity = t->arity;
    memcpy(dim, t->dim.e, sizeof t->dim.e);
    return 1;
}


int sema_is_numeric_scalar(ScalarKind s) { return s == SC_INT || s == SC_REAL || s == SC_COMPLEX; }

ScalarKind sema_promote(ScalarKind a, ScalarKind b) {
    if (a == b) return a;
    if (sema_is_numeric_scalar(a) && sema_is_numeric_scalar(b)) return a > b ? a : b;
    return SC_NONE;
}

int sema_can_promote(ScalarKind from, ScalarKind to) {
    if (from == to) return from != SC_NONE;
    return sema_is_numeric_scalar(from) && sema_is_numeric_scalar(to) && from < to;
}

int sema_is_zero_literal(const Node *e) {
    if (!e) return 0;
    if (e->kind == K_INT_LIT) return e->ival == 0;
    if (e->kind == K_REAL_LIT) return e->fval == 0.0;
    return 0;
}

int sema_dim_compatible(SemaCtx *ctx, Dim a, const Node *an, Dim b, const Node *bn) {
    if (!ctx->dimensioned) return 1;
    return dim_eq(a, b) || sema_is_zero_literal(an) || sema_is_zero_literal(bn);
}

typedef struct { const char *name; double scale; Dim dim; } UnitDef;

#define D_NONE {{0,0,0,0,0,0,0}}
#define D_M    {{1,0,0,0,0,0,0}}
#define D_L    {{0,1,0,0,0,0,0}}
#define D_T    {{0,0,1,0,0,0,0}}
#define D_CUR  {{0,0,0,1,0,0,0}}
#define D_TEMP {{0,0,0,0,1,0,0}}
#define D_AMT  {{0,0,0,0,0,1,0}}
#define D_E    {{1,2,-2,0,0,0,0}}
#define D_Q    {{0,0,1,1,0,0,0}}

#define EV_J 1.602176634e-19

static const UnitDef unit_table[] = {
    { "m", 1.0, D_L }, { "cm", 1e-2, D_L }, { "mm", 1e-3, D_L }, { "um", 1e-6, D_L },
    { "nm", 1e-9, D_L }, { "angstrom", 1e-10, D_L }, { "km", 1e3, D_L },
    { "s", 1.0, D_T }, { "ms", 1e-3, D_T }, { "us", 1e-6, D_T }, { "ns", 1e-9, D_T },
    { "ps", 1e-12, D_T }, { "fs", 1e-15, D_T },
    { "kg", 1.0, D_M }, { "g", 1e-3, D_M },
    { "J", 1.0, D_E }, { "eV", EV_J, D_E }, { "meV", EV_J * 1e-3, D_E },
    { "keV", EV_J * 1e3, D_E }, { "MeV", EV_J * 1e6, D_E },
    { "C", 1.0, D_Q }, { "A", 1.0, D_CUR },
    { "K", 1.0, D_TEMP }, { "mol", 1.0, D_AMT },
    { "rad", 1.0, D_NONE },
};

static const UnitDef *find_unit(const char *name) {
    for (size_t k = 0; k < sizeof unit_table / sizeof unit_table[0]; k++)
        if (strcmp(unit_table[k].name, name) == 0) return &unit_table[k];
    return NULL;
}

typedef struct { const char *name; double value; Dim dim; } ConstDef;

static const ConstDef const_table[] = {
    { "PI",                      3.141592653589793,   D_NONE },
    { "EULER_CONSTANT",          2.718281828459045,   D_NONE },
    { "SQRT_2",                  1.4142135623730951,  D_NONE },
    { "PLANCK_CONSTANT",         6.62607015e-34,      {{1,2,-1,0,0,0,0}} },
    { "REDUCED_PLANCK_CONSTANT", 1.054571817e-34,     {{1,2,-1,0,0,0,0}} },
    { "SPEED_OF_LIGHT",          299792458.0,         {{0,1,-1,0,0,0,0}} },
    { "BOLTZMANN_CONSTANT",      1.380649e-23,        {{1,2,-2,0,-1,0,0}} },
    { "ELEMENTARY_CHARGE",       1.602176634e-19,     D_Q },
    { "ELECTRON_MASS",           9.1093837139e-31,    D_M },
    { "PROTON_MASS",             1.67262192595e-27,   D_M },
    { "NEUTRON_MASS",            1.67492750056e-27,   D_M },
    { "VACUUM_PERMITTIVITY",     8.8541878188e-12,    {{-1,-3,4,2,0,0,0}} },
    { "VACUUM_PERMEABILITY",     1.25663706127e-6,    {{1,1,-2,-2,0,0,0}} },
    { "AVOGADRO_CONSTANT",       6.02214076e23,       {{0,0,0,0,0,-1,0}} },
};

int sema_const_info(const char *name, double *value, Dim *dim) {
    for (size_t k = 0; k < sizeof const_table / sizeof const_table[0]; k++)
        if (strcmp(const_table[k].name, name) == 0) {
            *value = const_table[k].value;
            *dim = const_table[k].dim;
            return 1;
        }
    return 0;
}


static int unit_eval(SemaCtx *ctx, const Node *u, double *scale, Dim *dim, int report) {
    if (!u) return 0;
    switch (u->kind) {
    case K_UNIT:
        return u->nkids > 0 && unit_eval(ctx, u->kids[0], scale, dim, report);
    case K_UNIT_ONE:
        *scale = 1.0; *dim = dim_zero();
        return 1;
    case K_UNIT_NAME: {
        const UnitDef *ud = find_unit(u->sval);
        if (!ud) {
            if (report) sema_error(ctx, u, "unknown unit '%s'", u->sval);
            return 0;
        }
        *scale = ud->scale; *dim = ud->dim;
        return 1;
    }
    case K_UNIT_MUL:
    case K_UNIT_DIV: {
        double s1 = 1, s2 = 1; Dim d1 = dim_zero(), d2 = dim_zero();
        if (u->nkids < 2) return 0;
        int ok1 = unit_eval(ctx, u->kids[0], &s1, &d1, report);
        int ok2 = unit_eval(ctx, u->kids[1], &s2, &d2, report); 
        if (!ok1 || !ok2) return 0;
        if (u->kind == K_UNIT_MUL) { *scale = s1 * s2; *dim = dim_mul(d1, d2); }
        else                       { *scale = s1 / s2; *dim = dim_div(d1, d2); }
        return 1;
    }
    case K_UNIT_POW: {
        double s = 1; Dim d = dim_zero();
        if (u->nkids < 1 || !unit_eval(ctx, u->kids[0], &s, &d, report)) return 0;
        *scale = pow(s, (double)u->ival);
        *dim = dim_pow(d, (double)u->ival);
        return 1;
    }
    default:
        if (report) sema_error(ctx, u, "malformed unit expression");
        return 0;
    }
}

int sema_eval_unit(SemaCtx *ctx, const Node *unit, double *scale, Dim *dim) {
    return unit_eval(ctx, unit, scale, dim, 1);
}

static int is_math_const(const char *n) {
    return strcmp(n, "PI") == 0 || strcmp(n, "EULER_CONSTANT") == 0 || strcmp(n, "SQRT_2") == 0;
}

static int scan_units(const Node *n) {
    if (!n) return 0;
    if (n->kind == K_ANNOT) return 1;
    if (n->kind == K_CONST && n->sval && !is_math_const(n->sval)) return 1;
    for (int k = 0; k < n->nkids; k++) if (scan_units(n->kids[k])) return 1;
    return 0;
}

// returns 1 (dimensioned) if any @ or any dimensioned constant appears 
int sema_scan_unit_mode(SemaCtx *ctx, Node *program) {
    (void)ctx;
    return scan_units(program);
}

static ConstVal cv_make(ScalarKind s) { ConstVal v; memset(&v, 0, sizeof v); v.scalar = s; return v; }
static ConstVal cv_int(int64_t x) { ConstVal v = cv_make(SC_INT); v.i = x; v.re = (double)x; return v; }
static ConstVal cv_bool(int b) { ConstVal v = cv_make(SC_BOOL); v.i = b ? 1 : 0; v.re = (double)v.i; return v; }
static ConstVal cv_real(double x, Dim d) { ConstVal v = cv_make(SC_REAL); v.re = x; v.dim = d; return v; }
static ConstVal cv_cplx(double complex z, Dim d) {
    ConstVal v = cv_make(SC_COMPLEX); v.re = creal(z); v.im = cimag(z); v.dim = d; return v;
}
static double complex cv_z(const ConstVal *v) { return v->re + v->im * I; }
static int cv_numeric(const ConstVal *v) { return sema_is_numeric_scalar(v->scalar); }
static int dcompat(const ConstVal *a, const ConstVal *b) {
    return a->zero_lit || b->zero_lit || dim_eq(a->dim, b->dim);
}

static int cv_convert(ConstVal *v, const char *to) {
    if (!to) return 0;
    if (strcmp(to, "bool") == 0) return v->scalar == SC_BOOL;
    if (!cv_numeric(v)) return 0;
    if (strcmp(to, "int") == 0) return v->scalar == SC_INT;
    if (strcmp(to, "real") == 0) {
        if (v->scalar == SC_COMPLEX) return 0;
        v->scalar = SC_REAL;
        return 1;
    }
    if (strcmp(to, "complex") == 0) { v->scalar = SC_COMPLEX; return 1; }
    return 0;
}

static int cv_binop(const char *op, const ConstVal *a, const ConstVal *b, ConstVal *out) {
    if (strcmp(op, "&&") == 0 || strcmp(op, "||") == 0) {
        if (a->scalar != SC_BOOL || b->scalar != SC_BOOL) return 0;
        *out = cv_bool(op[0] == '&' ? (a->i && b->i) : (a->i || b->i));
        return 1;
    }
    if (strcmp(op, "==") == 0 || strcmp(op, "!=") == 0) {
        int eq;
        if (a->scalar == SC_BOOL && b->scalar == SC_BOOL) eq = (a->i == b->i);
        else if (cv_numeric(a) && cv_numeric(b)) {
            if (!dcompat(a, b)) return 0;
            if (a->scalar == SC_INT && b->scalar == SC_INT) eq = (a->i == b->i);
            else eq = (a->re == b->re && a->im == b->im);
        } else return 0;
        *out = cv_bool(op[0] == '=' ? eq : !eq);
        return 1;
    }
    if (op[0] == '<' || op[0] == '>') {
        int r;
        if (!cv_numeric(a) || !cv_numeric(b)) return 0;
        if (a->scalar == SC_COMPLEX || b->scalar == SC_COMPLEX) return 0;
        if (!dcompat(a, b)) return 0;
        if (op[0] == '<') r = (op[1] == '=') ? a->re <= b->re : a->re < b->re;
        else              r = (op[1] == '=') ? a->re >= b->re : a->re > b->re;
        *out = cv_bool(r);
        return 1;
    }
    if (!cv_numeric(a) || !cv_numeric(b)) return 0;
    ScalarKind rs = sema_promote(a->scalar, b->scalar);
    switch (op[0]) {
    case '+':
    case '-': {
        double sg = (op[0] == '+') ? 1.0 : -1.0;
        if (!dcompat(a, b)) return 0;
        Dim d = a->zero_lit ? b->dim : a->dim;
        if (rs == SC_INT) { *out = cv_int(op[0] == '+' ? a->i + b->i : a->i - b->i); out->dim = d; }
        else if (rs == SC_REAL) *out = cv_real(a->re + sg * b->re, d);
        else *out = cv_cplx(cv_z(a) + sg * cv_z(b), d);
        return 1;
    }
    case '*': {
        Dim d = dim_mul(a->dim, b->dim);
        if (rs == SC_INT) { *out = cv_int(a->i * b->i); out->dim = d; }
        else if (rs == SC_REAL) *out = cv_real(a->re * b->re, d);
        else *out = cv_cplx(cv_z(a) * cv_z(b), d);
        return 1;
    }
    case '/': {
        Dim d = dim_div(a->dim, b->dim);
        if (rs == SC_INT) {
            if (b->i == 0) return 0;
            *out = cv_int(a->i / b->i); out->dim = d;       
        } else if (rs == SC_REAL) {
            if (b->re == 0.0) return 0;
            *out = cv_real(a->re / b->re, d);
        } else {
            double complex zb = cv_z(b);
            if (cabs(zb) == 0.0) return 0;
            *out = cv_cplx(cv_z(a) / zb, d);
        }
        return 1;
    }
    case '%':
        if (a->scalar != SC_INT || b->scalar != SC_INT || b->i == 0) return 0;
        if (!dim_is_zero(a->dim) || !dim_is_zero(b->dim)) return 0;
        *out = cv_int(a->i % b->i);
        return 1;
    case '^': {
        if (b->scalar == SC_COMPLEX || !dim_is_zero(b->dim)) return 0;
        if (a->scalar == SC_COMPLEX) {
            if (!dim_is_zero(a->dim)) return 0;
            double complex r = cpow(cv_z(a), b->re);
            if (!isfinite(creal(r)) || !isfinite(cimag(r))) return 0;
            *out = cv_cplx(r, dim_zero());
            return 1;
        }
        Dim d = dim_zero();
        if (!dim_is_zero(a->dim)) {          
            if (b->scalar != SC_INT) return 0;
            d = dim_pow(a->dim, (double)b->i);
        }
        double r = pow(a->re, b->re);
        if (!isfinite(r)) return 0;
        *out = cv_real(r, d);
        return 1;
    }
    default:
        return 0;
    }
}

static int ev(SemaCtx *ctx, const Node *e, ConstVal *out);

typedef double (*realfn)(double);
static const struct { const char *name; realfn fn; } trans_fns[] = {
    { "sin", sin }, { "cos", cos }, { "tan", tan }, { "asin", asin }, { "acos", acos },
    { "atan", atan }, { "sinh", sinh }, { "cosh", cosh }, { "tanh", tanh },
};

static int call1(const char *f, const ConstVal *a, ConstVal *out) {
    int cx = (a->scalar == SC_COMPLEX);
    double complex z = cv_z(a);
    double x = a->re, r;
    Dim nd = dim_zero();

    if (!strcmp(f, "abs"))  { *out = cv_real(cx ? cabs(z) : fabs(x), a->dim); return 1; }
    if (!strcmp(f, "real")) { *out = cv_real(a->re, a->dim); return 1; }
    if (!strcmp(f, "imag")) { *out = cv_real(a->im, a->dim); return 1; }
    if (!strcmp(f, "arg"))  { *out = cv_real(carg(z), nd); return 1; }
    if (!strcmp(f, "conj")) { *out = cv_cplx(conj(z), a->dim); return 1; }
    if (!strcmp(f, "floor") || !strcmp(f, "ceil")) {
        if (cx) return 0;
        *out = cv_real(f[0] == 'f' ? floor(x) : ceil(x), a->dim);
        return 1;
    }
    if (!strcmp(f, "sqrt")) {
        if (cx) { *out = cv_cplx(csqrt(z), dim_sqrt(a->dim)); return 1; }
        if (x < 0) return 0;
        *out = cv_real(sqrt(x), dim_sqrt(a->dim));
        return 1;
    }
    
    if (!dim_is_zero(a->dim)) return 0;
    if (!strcmp(f, "exp")) {
        if (cx) { double complex c = cexp(z); if (!isfinite(creal(c))) return 0; *out = cv_cplx(c, nd); return 1; }
        r = exp(x);
        if (!isfinite(r)) return 0;
        *out = cv_real(r, nd);
        return 1;
    }
    if (!strcmp(f, "log")) {
        if (cx) { if (cabs(z) == 0.0) return 0; *out = cv_cplx(clog(z), nd); return 1; }
        if (x <= 0) return 0;
        *out = cv_real(log(x), nd);
        return 1;
    }
    if (!strcmp(f, "log10")) {
        if (cx || x <= 0) return 0;
        *out = cv_real(log10(x), nd);
        return 1;
    }
    for (size_t k = 0; k < sizeof trans_fns / sizeof trans_fns[0]; k++)
        if (!strcmp(f, trans_fns[k].name)) {
            if (cx) return 0;
            r = trans_fns[k].fn(x);
            if (!isfinite(r)) return 0;
            *out = cv_real(r, nd);
            return 1;
        }
    return 0;
}

static int call2(const char *f, const ConstVal *a, const ConstVal *b, ConstVal *out) {
    int cx = (a->scalar == SC_COMPLEX || b->scalar == SC_COMPLEX);
    if (!strcmp(f, "pow")) {
        if (!cx) return cv_binop("^", a, b, out);
        if (!dim_is_zero(a->dim) || !dim_is_zero(b->dim)) return 0;
        double complex r = cpow(cv_z(a), cv_z(b));
        if (!isfinite(creal(r)) || !isfinite(cimag(r))) return 0;
        *out = cv_cplx(r, dim_zero());
        return 1;
    }
    if (cx || !dcompat(a, b)) return 0;
    if (!strcmp(f, "min") || !strcmp(f, "max")) {
        double r = (f[1] == 'i') ? fmin(a->re, b->re) : fmax(a->re, b->re);
        *out = cv_real(r, a->zero_lit ? b->dim : a->dim);
        return 1;
    }
    if (!strcmp(f, "atan2")) {
        *out = cv_real(atan2(a->re, b->re), dim_zero());
        return 1;
    }
    return 0;
}

static int ev_call(SemaCtx *ctx, const Node *e, ConstVal *out) {
    const char *f = e->sval;
    const Node *al;
    ConstVal a, b;
    int n;
    if (!f || !sema_is_builtin_call(f)) return 0;      
    al = e->nkids > 0 ? e->kids[0] : NULL;
    n = al ? al->nkids : 0;
    if (n < 1 || n > 2) return 0;
    if (!ev(ctx, al->kids[0], &a) || !cv_numeric(&a)) return 0;
    if (n == 1) return call1(f, &a, out);
    if (!ev(ctx, al->kids[1], &b) || !cv_numeric(&b)) return 0;
    return call2(f, &a, &b, out);
}

static int ev_annot(SemaCtx *ctx, const Node *e, ConstVal *out) {
    const Node *base;
    double sc = 1.0;
    Dim ud = dim_zero();
    if (e->nkids < 2) return 0;
    base = e->kids[0];
    if (!unit_eval(ctx, e->kids[1], &sc, &ud, 0)) return 0;
    if (base->kind == K_INT_LIT) { *out = cv_real((double)base->ival * sc, ud); return 1; }
    if (base->kind == K_REAL_LIT) { *out = cv_real(base->fval * sc, ud); return 1; }
    if (base->kind == K_CONST) {
        double v; Dim cd;
        if (!sema_const_info(base->sval, &v, &cd) || !dim_eq(cd, ud)) return 0;
        *out = cv_real(v, cd);                         
        return 1;
    }
    return 0;
}

static int ev(SemaCtx *ctx, const Node *e, ConstVal *out) {
    if (!e) return 0;
    switch (e->kind) {
    case K_INT_LIT:
        *out = cv_int(e->ival); out->zero_lit = (e->ival == 0);
        return 1;
    case K_REAL_LIT:
        *out = cv_real(e->fval, dim_zero()); out->zero_lit = (e->fval == 0.0);
        return 1;
    case K_BOOL_LIT:
        *out = cv_bool(e->ival != 0);
        return 1;
    case K_CONST: {
        double v; Dim d;
        if (!sema_const_info(e->sval, &v, &d)) return 0;
        *out = cv_real(v, d);
        return 1;
    }
    case K_ANNOT:
        return ev_annot(ctx, e, out);
    case K_UNOP: {
        ConstVal a;
        if (e->nkids < 1 || !ev(ctx, e->kids[0], &a)) return 0;
        if (e->sval[0] == '!') {
            if (a.scalar != SC_BOOL) return 0;
            *out = cv_bool(!a.i);
            return 1;
        }
        if (!cv_numeric(&a)) return 0;
        *out = a;
        if (e->sval[0] == '-') { out->i = -a.i; out->re = -a.re; out->im = -a.im; }
        return 1;
    }
    case K_BINOP: {
        ConstVal a, b;
        if (e->nkids < 2 || !ev(ctx, e->kids[0], &a) || !ev(ctx, e->kids[1], &b)) return 0;
        return cv_binop(e->sval, &a, &b, out);
    }
    case K_CALL:
        return ev_call(ctx, e, out);
    case K_IDENT: {
        // a global, non-array variable whose initializer is itself constant 
        Symbol *s = sema_lookup(ctx, e->sval);
        const Node *d, *init;
        ConstVal v;
        if (!s || s->kind != SYM_VAR || !s->is_global || s->is_array || !s->decl) return 0;
        d = s->decl;
        if (d->kind != K_VAR_DECL || d->nkids < 3) return 0;
        if (d->kids[1]->nkids > 0) return 0;               
        init = d->kids[2];
        if (init->kind == K_EMPTY || init->kind == K_INIT_LIST) return 0;
        if (!ev(ctx, init, &v) || !cv_convert(&v, d->kids[0]->sval)) return 0;
        v.zero_lit = 0;
        *out = v;
        return 1;
    }
    default:
        return 0;       
    }
}

int sema_const_eval(SemaCtx *ctx, Node *e, ConstVal *out) { return ev(ctx, e, out); }

int sema_const_int(SemaCtx *ctx, Node *e, int64_t *out) {
    ConstVal v;
    if (!ev(ctx, e, &v) || v.scalar != SC_INT) return 0;
    *out = v.i;
    return 1;
}

int sema_const_real(SemaCtx *ctx, Node *e, double *out, Dim *dim) {
    ConstVal v;
    if (!ev(ctx, e, &v) || (v.scalar != SC_INT && v.scalar != SC_REAL)) return 0;
    *out = v.re;
    if (dim) *dim = v.dim;
    return 1;
}

Type *sema_check_const(SemaCtx *ctx, Node *c) {
    double v; Dim d;
    Type *t;
    if (!c->sval || !sema_const_info(c->sval, &v, &d)) {
        sema_error(ctx, c, "unknown constant '%s'", c->sval ? c->sval : "?");
        sema_set_type(ctx, c, type_error());
        return type_error();
    }
    t = type_scalar(ctx, SC_REAL, d);
    sema_set_type(ctx, c, t);
    return t;
}

// '@' is allowed only on a numeric literal (convert to SI, tag dimension)
  //  or on a built-in constant (check dimension, never rescale). 
Type *sema_check_annot(SemaCtx *ctx, Node *a) {
    Node *base = a->nkids > 0 ? a->kids[0] : NULL;
    Node *unit = a->nkids > 1 ? a->kids[1] : NULL;
    double scale = 1.0;
    Dim ud = dim_zero();
    int unit_ok = unit_eval(ctx, unit, &scale, &ud, 1);
    Type *res = type_error();

    if (base && (base->kind == K_INT_LIT || base->kind == K_REAL_LIT)) {
        sema_set_type(ctx, base, type_scalar(ctx, base->kind == K_INT_LIT ? SC_INT : SC_REAL, dim_zero()));
        if (unit_ok) res = type_scalar(ctx, SC_REAL, ud);
    } else if (base && base->kind == K_CONST) {
        Type *ct = sema_check_const(ctx, base);
        if (unit_ok && !type_is_error(ct)) {
            if (dim_eq(ct->dim, ud)) res = ct;
            else {
                char b1[128], b2[128];
                sema_error(ctx, a, "unit dimension %s does not match dimension %s of constant %s",
                           dim_to_string(ud, b1, sizeof b1), dim_to_string(ct->dim, b2, sizeof b2), base->sval);
            }
        }
    } else {
        sema_error(ctx, a, "'@' can only be applied to a numeric literal or a built-in constant");
        if (base) sema_check_expr(ctx, base);  
    }
    if (type_is_error(res)) sema_mark_error(ctx, a);
    sema_set_type(ctx, a, res);
    return res;
}