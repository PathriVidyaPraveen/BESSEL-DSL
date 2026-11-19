#include <stdint.h>
#include <string.h>
#include "sema.h"

typedef struct FnState {
    Node *fn;
    ScalarKind ret;
    int have_dim;
    Dim ret_dim;
} FnState;

static FnState *cur_fn = NULL;
static int probe_depth = 0;

typedef struct CallCache {
    struct CallCache *next;
    int nargs;
    Dim *dims;
    Type *result;
} CallCache;

//converts a type into a readable string
static const char *ts(const Type *t) {
    static char buf[4][160];
    static int k;
    return type_to_string(t, buf[k++ & 3], 160);
}

//converts a dimension into a readable string
static const char *ds(Dim d) {
    static char buf[4][128];
    static int k;
    return dim_to_string(d, buf[k++ & 3], 128);
}

//checks whether a type is missing or has an error
static int bad(const Type *t) {
    return !t || type_is_error(t);
}

//marks a node as having an error and returns the error type
static Type *fail(SemaCtx *ctx, const Node *n) {
    sema_mark_error(ctx, n);
    return type_error();
}

//checks that array sizes are valid and stores them in the shape
static int check_dims(SemaCtx *ctx, Node *dims, int shape[TYPE_MAX_RANK]) {
    int ok = 1;
    if (dims->nkids > TYPE_MAX_RANK) {
        sema_error(ctx, dims, "arrays can have at most %d dimensions", TYPE_MAX_RANK);
        return 0;
    }
    for (int k = 0; k < dims->nkids; k++) {
        Node *e = dims->kids[k];
        if (e->kind != K_INT_LIT) {
            sema_error(ctx, e, "array size must be an integer literal");
            ok = 0;
        } else if (e->ival <= 0 || e->ival > 1000000000) {
            sema_error(ctx, e, "array size must be a positive integer, got %lld", (long long)e->ival);
            ok = 0;
        } else {
            shape[k] = (int)e->ival;
        }
    }
    return ok;
}

//checks a variable declaration and returns its type
Type *sema_check_var_decl(SemaCtx *ctx, Node *decl) {
    Node *tn, *dims, *init;
    ScalarKind sc;
    int shape[TYPE_MAX_RANK] = {0};
    int rank, sizes_ok;
    Type *it, *res;
    if (decl->nkids < 3) return fail(ctx, decl);
    tn = decl->kids[0];
    dims = decl->kids[1];
    init = decl->kids[2];
    sc = sema_scalar_from_name(tn->sval);
    rank = dims->nkids;
    sizes_ok = check_dims(ctx, dims, shape);
    if (rank > TYPE_MAX_RANK) rank = TYPE_MAX_RANK;
    if (init->kind == K_EMPTY) {
        if (!sizes_ok) return fail(ctx, decl);
        res = rank ? type_array(ctx, sc, dim_zero(), rank, shape) : type_scalar(ctx, sc, dim_zero());
        sema_set_type(ctx, decl, res);
        return res;
    }
    if (rank == 0) {
        if (init->kind == K_INIT_LIST) {
            sema_error(ctx, init, "scalar variable '%s' cannot be initialized with a list", decl->sval);
            return fail(ctx, decl);
        }
        it = sema_check_expr(ctx, init);
        if (bad(it)) return fail(ctx, decl);
        if (it->kind != TY_VALUE || !sema_can_promote(it->scalar, sc)) {
            sema_error(ctx, init, "cannot initialize %s variable '%s' with a value of type %s",
                       scalar_name(sc), decl->sval, ts(it));
            return fail(ctx, decl);
        }
        res = type_scalar(ctx, sc, it->dim);
        sema_set_type(ctx, decl, res);
        return res;
    }
    if (init->kind != K_INIT_LIST) {
        sema_error(ctx, init, "array '%s' must be initialized with a brace list { ... }", decl->sval);
        return fail(ctx, decl);
    }
    it = sema_check_expr(ctx, init);
    if (bad(it) || !sizes_ok) return fail(ctx, decl);
    if (it->kind != TY_ARRAY) return fail(ctx, decl);
    {
        int same = (it->rank == rank);
        for (int k = 0; same && k < rank; k++)
            same = (it->shape[k] == shape[k]);
        if (!same) {
            Type *got = type_array(ctx, it->scalar, dim_zero(), it->rank, it->shape);
            Type *want = type_array(ctx, it->scalar, dim_zero(), rank, shape);
            sema_error(ctx, init, "initializer for '%s' does not match its declared shape: got %s, expected %s", decl->sval, ts(got), ts(want));
            return fail(ctx, decl);
        }
    }
    if (!sema_can_promote(it->scalar, sc)) {
        sema_error(ctx, init, "cannot initialize %s array '%s' with %s elements", scalar_name(sc), decl->sval, scalar_name(it->scalar));
        return fail(ctx, decl);
    }
    res = type_array(ctx, sc, it->dim, rank, shape);
    sema_set_type(ctx, decl, res);
    return res;
}

//checks that a statement ends in a return on every path (spec 2.1.7: the last
//statement of a function body is `return expr;` or an if/else whose branches
//both end this way)
static int always_returns(const Node *s) {
    if (!s) return 0;
    switch (s->kind) {
    case K_RETURN:
        return 1;
    case K_BLOCK:
        return s->nkids > 0 && always_returns(s->kids[s->nkids - 1]);
    case K_IF:
        return s->nkids >= 3 && s->kids[2]->kind != K_EMPTY && always_returns(s->kids[1]) && always_returns(s->kids[2]);
    default:
        return 0;
    }
}

//declares a function parameter using its declared or actual argument type
static void declare_param(SemaCtx *ctx, Node *p, const Type *argt) {
    ScalarKind sc = sema_scalar_from_name(p->kids[0]->sval);
    Node *dims = p->kids[1];
    int shape[TYPE_MAX_RANK] = {0};
    int rank = dims->nkids;
    Dim d = dim_zero();
    Type *ty;
    Symbol *s;
    if (argt && ctx->dimensioned && (argt->kind == TY_VALUE || argt->kind == TY_ARRAY))
        d = argt->dim;
    if (!check_dims(ctx, dims, shape))
        ty = type_error();
    else if (rank > 0)
        ty = type_array(ctx, sc, d, rank, shape);
    else
        ty = type_scalar(ctx, sc, d);
    s = sema_declare(ctx, p->sval, SYM_PARAM, p, ty);
    if (s) s->is_array = (rank > 0);
    sema_set_type(ctx, p, ty);
}

//checks a function body and determines the dimension of its return value
static Dim check_function(SemaCtx *ctx, Node *fn, Type **argt, int nargs, int *failed) {
    Node *params = fn->kids[1], *body = fn->kids[2];
    FnState st, *saved_fn = cur_fn;
    int saved_dimensioned = ctx->dimensioned;
    int errors_before = ctx->errors;
    int probe = (argt == NULL);
    memset(&st, 0, sizeof st);
    st.fn = fn;
    st.ret = sema_scalar_from_name(fn->kids[0]->sval);
    st.ret_dim = dim_zero();
    cur_fn = &st;
    if (probe) {
        ctx->dimensioned = 0;
        probe_depth++;
    }
    sema_begin_function(ctx, fn);
    for (int k = 0; k < params->nkids; k++)
        declare_param(ctx, params->kids[k], (!probe && k < nargs) ? argt[k] : NULL);
    for (int k = 0; k < body->nkids; k++)
        sema_check_stmt(ctx, body->kids[k]);
    if (!always_returns(body))
        sema_error(ctx, fn, "function '%s' does not return a value on every path", fn->sval);
    sema_end_function(ctx);
    if (probe) {
        probe_depth--;
        ctx->dimensioned = saved_dimensioned;
    }
    cur_fn = saved_fn;
    *failed = (ctx->errors > errors_before);
    return st.ret_dim;
}

//checks a function when it is first defined
Type *sema_check_func_def(SemaCtx *ctx, Node *fn) {
    int failed = 0;
    Type *t;
    if (fn->nkids < 3) return fail(ctx, fn);
    check_function(ctx, fn, NULL, 0, &failed);
    if (failed) sema_mark_error(ctx, fn);
    t = type_function(ctx, sema_scalar_from_name(fn->kids[0]->sval), fn->kids[1]->nkids);
    sema_set_type(ctx, fn, t);
    return t;
}

//checks a function call using the dimensions of its arguments
Type *sema_check_user_call(SemaCtx *ctx, Node *fd, Type **argt, int nargs, Node *call) {
    ScalarKind ret = sema_scalar_from_name(fd->kids[0]->sval);
    Symbol *fs;
    CallCache *c;
    Dim *dims, rd;
    Type *res;
    int failed = 0;
    (void)call;
    if (probe_depth > 0) return type_scalar(ctx, ret, dim_zero());
    if (sema_has_error(ctx, fd)) return type_error();
    dims = sema_alloc(ctx, (size_t)(nargs > 0 ? nargs : 1) * sizeof *dims);
    for (int k = 0; k < nargs; k++)
        dims[k] = (ctx->dimensioned && argt[k]) ? argt[k]->dim : dim_zero();
    fs = sema_lookup(ctx, fd->sval);
    if (fs && fs->decl != fd) fs = NULL;
    for (c = fs ? (CallCache *)fs->extra : NULL; c; c = c->next) {
        int same = (c->nargs == nargs);
        for (int k = 0; same && k < nargs; k++)
            same = dim_eq(c->dims[k], dims[k]);
        if (same) return c->result;
    }
    rd = check_function(ctx, fd, argt, nargs, &failed);
    res = failed ? type_error() : type_scalar(ctx, ret, ctx->dimensioned ? rd : dim_zero());
    if (fs) {
        c = sema_alloc(ctx, sizeof *c);
        c->nargs = nargs;
        c->dims = dims;
        c->result = res;
        c->next = (CallCache *)fs->extra;
        fs->extra = c;
    }
    return res;
}

//checks a statement in its own scope when needed
static void check_sub(SemaCtx *ctx, Node *s) {
    if (!s || s->kind == K_EMPTY) return;
    if (s->kind == K_BLOCK) {
        sema_check_stmt(ctx, s);
        return;
    }
    sema_scope_push(ctx, SCOPE_BLOCK);
    sema_check_stmt(ctx, s);
    sema_scope_pop(ctx);
}

//checks that a condition has boolean type
static void check_cond(SemaCtx *ctx, Node *c, const char *what) {
    Type *t = sema_check_expr(ctx, c);
    if (bad(t)) return;
    if (t->kind != TY_VALUE || t->scalar != SC_BOOL)
        sema_error(ctx, c, "the %s condition must be bool, got %s", what, ts(t));
}

//finds the identifier at the start of an assignment target
static Node *lvalue_root(Node *lv) {
    while (lv && lv->kind == K_INDEX && lv->nkids > 0)
        lv = lv->kids[0];
    return lv;
}

//checks an assignment and applies the type, dimension and purity rules
static void check_assign(SemaCtx *ctx, Node *s) {
    const char *op = s->sval ? s->sval : "=";
    Node *lhs, *rhs, *root;
    Type *lt, *rt;
    Symbol *sym;
    if (s->nkids < 2) return;
    lhs = s->kids[0];
    rhs = s->kids[1];
    lt = sema_check_expr(ctx, lhs);
    rt = sema_check_expr(ctx, rhs);
    root = lvalue_root(lhs);
    sym = (root && root->kind == K_IDENT) ? sema_get_symbol(ctx, root) : NULL;
    if (!sym) return;
    if (sym->kind != SYM_VAR && sym->kind != SYM_PARAM) {
        sema_error(ctx, lhs, "cannot assign to %s '%s'", sema_symkind_name(sym->kind), sym->name);
        return;
    }
    if (sym->is_global) {
        sema_error(ctx, lhs, "cannot assign to global variable '%s': functions must be pure", sym->name);
        return;
    }
    if (sym->kind == SYM_PARAM && sym->is_array) {
        sema_error(ctx, lhs, "array parameter '%s' is read-only", sym->name);
        return;
    }
    if (bad(lt) || bad(rt)) return;
    if (lt->kind != TY_VALUE) {
        sema_error(ctx, lhs, "'%s' is an array here; assign to its elements one at a time (whole-array assignment is not supported)", sym->name);
        return;
    }
    if (rt->kind != TY_VALUE) {
        sema_error(ctx, rhs, "cannot assign a value of type %s to '%s'", ts(rt), sym->name);
        return;
    }
    sema_set_type(ctx, s, lt);
    if (op[0] == '=') {
        if (!sema_can_promote(rt->scalar, lt->scalar))
            sema_error(ctx, rhs, "cannot assign %s to '%s' of type %s", ts(rt), sym->name, scalar_name(lt->scalar));
        else if (!sema_dim_compatible(ctx, lt->dim, lhs, rt->dim, rhs))
            sema_error(ctx, s, "dimension mismatch in assignment to '%s': %s vs %s", sym->name, ds(lt->dim), ds(rt->dim));

        return;
    }
    if (!sema_is_numeric_scalar(lt->scalar) || !sema_is_numeric_scalar(rt->scalar)) {
        sema_error(ctx, s, "'%s' needs numeric operands, got %s and %s", op, ts(lt), ts(rt));
        return;
    }
    {
        ScalarKind rs = sema_promote(lt->scalar, rt->scalar);
        int64_t v;
        if (!sema_can_promote(rs, lt->scalar)) {
            sema_error(ctx, s, "'%s' would turn '%s' of type %s into %s", op, sym->name, scalar_name(lt->scalar), scalar_name(rs));
            return;
        }
        if (op[0] == '+' || op[0] == '-') {
            if (!sema_dim_compatible(ctx, lt->dim, lhs, rt->dim, rhs))
                sema_error(ctx, s, "dimension mismatch in '%s' on '%s': %s vs %s", op, sym->name, ds(lt->dim), ds(rt->dim));
            return;
        }
        if (ctx->dimensioned && !dim_is_zero(rt->dim)) {
            sema_error(ctx, s, "'%s' needs a dimensionless right-hand side because the dimension of '%s' is fixed (got %s)", op, sym->name, ds(rt->dim));
            return;
        }
        if (op[0] == '/' && rs == SC_INT && sema_const_int(ctx, rhs, &v) && v == 0)
            sema_error(ctx, s, "integer division by zero");
    }
}

//checks whether a return statement is valid for the current function
static void check_return(SemaCtx *ctx, Node *s) {
    Node *e = s->nkids > 0 ? s->kids[0] : NULL;
    Type *t;
    if (!cur_fn) {
        sema_error(ctx, s, "return statement outside a function");
        return;
    }
    if (!e || e->kind == K_EMPTY) {
        sema_error(ctx, s, "'return;' is not allowed: a function must return a value");
        return;
    }
    t = sema_check_expr(ctx, e);
    if (bad(t)) return;
    if (t->kind != TY_VALUE || !sema_can_promote(t->scalar, cur_fn->ret)) {
        sema_error(ctx, e, "return type mismatch: function '%s' returns %s but the expression has type %s", cur_fn->fn->sval, scalar_name(cur_fn->ret), ts(t));
        return;
    }
    if (ctx->dimensioned && !sema_is_zero_literal(e)) {
        if (!cur_fn->have_dim) {
            cur_fn->have_dim = 1;
            cur_fn->ret_dim = t->dim;
        } else if (!dim_eq(cur_fn->ret_dim, t->dim)) {
            sema_error(ctx, e, "return statements of '%s' disagree on dimension: %s vs %s", cur_fn->fn->sval, ds(cur_fn->ret_dim), ds(t->dim));
        }
    }
}

//checks a local declaration and adds its name to the current scope
static Symbol *check_local_decl(SemaCtx *ctx, Node *s) {
    Type *t = sema_check_var_decl(ctx, s);
    Symbol *sym = sema_declare(ctx, s->sval, SYM_VAR, s, t);
    if (sym && s->nkids > 1)
        sym->is_array = (s->kids[1]->nkids > 0);
    return sym;
}

//checks each statement and applies its semantic rules
void sema_check_stmt(SemaCtx *ctx, Node *s) {
    if (!s) return;
    switch (s->kind) {
    case K_BLOCK:
        sema_scope_push(ctx, SCOPE_BLOCK);
        for (int k = 0; k < s->nkids; k++)
            sema_check_stmt(ctx, s->kids[k]);
        sema_scope_pop(ctx);
        break;
    case K_VAR_DECL:
        check_local_decl(ctx, s);
        break;
    case K_ASSIGN:
        check_assign(ctx, s);
        break;
    case K_IF:
        if (s->nkids < 3) break;
        check_cond(ctx, s->kids[0], "if");
        check_sub(ctx, s->kids[1]);
        check_sub(ctx, s->kids[2]);
        break;
    case K_WHILE:
        if (s->nkids < 2) break;
        check_cond(ctx, s->kids[0], "while");
        check_sub(ctx, s->kids[1]);
        break;
    case K_DO_WHILE:
        if (s->nkids < 2) break;
        check_sub(ctx, s->kids[0]);
        check_cond(ctx, s->kids[1], "do-while");
        break;
    case K_FOR: {
        if (s->nkids < 4) break;
        sema_scope_push(ctx, SCOPE_FOR);
        Symbol *init_failed_sym = NULL;
        if (s->kids[0]->kind == K_VAR_DECL) {
            if (!check_local_decl(ctx, s->kids[0])) {
                sema_scope_pop(ctx);
                break;
            }
        } else if (s->kids[0]->kind != K_EMPTY) {
            int errs_before = ctx->errors;
            sema_check_stmt(ctx, s->kids[0]);
            if (ctx->errors > errs_before && s->kids[0]->kind == K_ASSIGN && s->kids[0]->nkids > 0) {
                Node *root = lvalue_root(s->kids[0]->kids[0]);
                init_failed_sym = (root && root->kind == K_IDENT) ? sema_lookup(ctx, root->sval) : NULL;
            }
        }
        if (s->kids[1]->kind != K_EMPTY)
            check_cond(ctx, s->kids[1], "for");
        if (s->kids[2]->kind != K_EMPTY) {
            if (init_failed_sym && s->kids[2]->kind == K_ASSIGN && s->kids[2]->nkids > 0) {
                Node *root2 = lvalue_root(s->kids[2]->kids[0]);
                Symbol *sym2 = (root2 && root2->kind == K_IDENT) ? sema_lookup(ctx, root2->sval) : NULL;
                if (sym2 && sym2 == init_failed_sym) {
                    if (s->kids[2]->nkids > 1) {
                        sema_check_expr(ctx, s->kids[2]->kids[1]);
                    }
                    goto for_body;
                }
            }
            sema_check_stmt(ctx, s->kids[2]);
        }
for_body:
        check_sub(ctx, s->kids[3]);
        sema_scope_pop(ctx);
        break;
    }
    case K_RETURN:
        check_return(ctx, s);
        break;
    case K_PRINT:
        sema_error(ctx, s, "print is not allowed: functions must be pure");
        break;
    case K_CALL_STMT:
        sema_error(ctx, s, "a call cannot be used as a statement: functions are pure, so the result of a call cannot be ignored");
        break;
    case K_EMPTY:
    case NK_ERROR:
        break;
    default:
        sema_error(ctx, s, "internal: unexpected statement node '%s'", s->name ? s->name : "?");
        break;
    }
}