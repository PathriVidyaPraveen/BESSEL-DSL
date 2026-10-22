#include <string.h>
#include "sema.h"

// int sema_scan_unit_mode(SemaCtx *ctx, Node *program){
//     (void)ctx; (void)program;
//     return 0;
// }

// const char *type_to_string(const Type *t, char *buf, size_t size){
//     (void)t;
//     if(size > 0){
//         strncpy(buf, "?", size - 1); buf[size - 1] = '\0';
//     }
//     return buf;
// }

// int sema_type_field_info(const Type *t, const char **scalar, int *arity, double dim[7]){
//     (void)t; (void)scalar; (void)arity; (void)dim;
//     return 0;
// }



// Type *sema_check_expr(SemaCtx *ctx, Node *e){
//     if (!e) return NULL;
//     switch (e->kind){
//     case K_IDENT:
//         sema_resolve(ctx, e->sval, e);
//         return NULL;
//     case K_CALL: 
//         if (!sema_is_builtin_call(e->sval)) sema_resolve(ctx, e->sval, e);
//         break;
        
//     case K_CONST:
//         return sema_check_const(ctx, e);
//     case K_ANNOT:
//         return sema_check_annot(ctx, e);

//     case K_UNIT:
//     case K_STRING_LIT:
//         return NULL;
//     default:
//         break;
//     }
//     for(int k = 0; k < e->nkids; k++){
//         sema_check_expr(ctx, e->kids[k]);
//     }
//     return NULL;
// }


static void walk_decl_parts(SemaCtx *ctx, Node *decl){
    for(int k = 0; k < decl->nkids; k++){
        Node *part = decl->kids[k];
        if (part->kind == K_TYPE || part->kind == K_EMPTY) continue;
        sema_check_expr(ctx, part); 
    }
}

Type *sema_check_var_decl(SemaCtx *ctx, Node *decl){
    walk_decl_parts(ctx, decl); 
    return NULL;
}

Type *sema_check_func_def(SemaCtx *ctx, Node *fn) {
    Node *params = fn->kids[1];
    Node *body   = fn->kids[2];
    sema_begin_function(ctx, fn);
    for(int k = 0; k < params->nkids; k++){
        Node *p = params->kids[k];
        walk_decl_parts(ctx, p);
        sema_declare(ctx, p->sval, SYM_PARAM, p, NULL);
    }
    for(int k = 0; k < body->nkids; k++){
        sema_check_stmt(ctx, body->kids[k]);
    }
    sema_end_function(ctx);
    return NULL;
}

void sema_check_stmt(SemaCtx *ctx, Node *s){
    if (!s) return;
    switch (s->kind){
    case K_BLOCK:
        sema_scope_push(ctx, SCOPE_BLOCK);
        for (int k = 0; k < s->nkids; k++) sema_check_stmt(ctx, s->kids[k]);
        sema_scope_pop(ctx);
        break;
    case K_VAR_DECL:
        sema_check_var_decl(ctx, s);
        sema_declare(ctx, s->sval, SYM_VAR, s, NULL);
        break;
    case K_FOR:
        sema_scope_push(ctx, SCOPE_FOR);
        sema_check_stmt(ctx, s->kids[0]);
        sema_check_expr(ctx, s->kids[1]);
        sema_check_stmt(ctx, s->kids[2]);
        sema_check_stmt(ctx, s->kids[3]);
        sema_scope_pop(ctx);
        break;
    case K_IF: case K_WHILE: case K_DO_WHILE:
        for (int k = 0; k < s->nkids; k++) {
            Node *c = s->kids[k];
            int is_stmt = (s->kind == K_IF) ? (k > 0): (s->kind == K_WHILE) ? (k == 1) : (k == 0);
            if (is_stmt) sema_check_stmt(ctx, c);
            else sema_check_expr(ctx, c);
        }
        break;
    case K_EMPTY: case NK_ERROR:
        break;
    default: 
        for (int k = 0; k < s->nkids; k++) {
            sema_check_expr(ctx, s->kids[k]);
        }
        break;
    }
}

static void resolve_field_name(SemaCtx *ctx, Node *n){
    sema_resolve(ctx, n->sval, n);
}

Type *sema_check_domain(SemaCtx *ctx, Node *d){
    for (int k = 0; k < d->nkids; k++){
        sema_check_expr(ctx, d->kids[k]);
    }
    return NULL;
}

Type *sema_check_field(SemaCtx *ctx, Node *f){
    (void)ctx;(void)f;
    return NULL;
}

void sema_check_initial(SemaCtx *ctx, Node *in) {
    resolve_field_name(ctx, in);
    Node *params = in->kids[0];
    for (int k = 0; k < params->nkids; k++){
        sema_resolve(ctx, params->kids[k]->sval, params->kids[k]);
    }
    sema_check_expr(ctx, in->kids[1]);
}

void sema_check_boundary(SemaCtx *ctx, Node *b){
    resolve_field_name(ctx, b);
    sema_check_expr(ctx, b->kids[0]);
}

void sema_check_evolve(SemaCtx *ctx, Node *ev){
    resolve_field_name(ctx, ev);
    for (int k = 0; k < ev->nkids; k++) {
        sema_check_expr(ctx, ev->kids[k]);
    }
}

void sema_check_symmetry(SemaCtx *ctx, Node *sy){
    resolve_field_name(ctx, sy);
}

void sema_program_checks(SemaCtx *ctx){
    (void)ctx;
}

void sema_record_fill_grid(SemaCtx *ctx, SemProgram *p){
    (void)ctx; (void)p;
}


void sema_check_equation(SemaCtx *ctx, Node *eq){
    sema_check_expr(ctx, eq->kids[0]);
    sema_check_expr(ctx, eq->kids[1]);
}

Type *sema_check_operator(SemaCtx *ctx, Node *op){
    sema_check_expr(ctx, op->kids[0]);
    return NULL;
}

Type *sema_check_observable(SemaCtx *ctx, Node *obs){
    sema_check_expr(ctx, obs->kids[0]);
    return NULL;
}

void sema_record_fill_equation(SemaCtx *ctx, SemProgram *p){
    (void)ctx; (void)p;
}

Type *sema_operator_binop(SemaCtx *ctx, Node *at, const char *op, Type *lt, Type *rt){
    int lo = lt->kind == TY_OPERATOR, ro = rt->kind == TY_OPERATOR;
    int arity = lo ? lt->arity : 0;
    if (ro && rt->arity) {
        if (arity && arity != rt->arity) {
            sema_error(ctx, at, "operator arity mismatch in '%s': %d vs %d", op, arity, rt->arity);
            return type_error();
        }
        arity = rt->arity;
    }
    if (op[0] == '+' || op[0] == '-') {
        if (lo && ro) return type_operator(ctx, arity, lt->dim);
        sema_error(ctx, at, "an operator can only be added to or subtracted from another operator");
        return type_error();
    }
    
    if (lo && ro) return type_operator(ctx, arity, dim_mul(lt->dim, rt->dim));
    if (lo && rt->kind == TY_VALUE) return type_operator(ctx, arity, dim_mul(lt->dim, rt->dim));
    if (ro && lt->kind == TY_VALUE) return type_operator(ctx, arity, dim_mul(lt->dim, rt->dim));
    if (lo && rt->kind == TY_FIELD) {
        if (lt->arity && lt->arity != rt->arity) {
            sema_error(ctx, at, "operator expects arity %d, field has arity %d", lt->arity, rt->arity);
            return type_error();
        }
        return type_field(ctx, SC_COMPLEX, rt->arity, dim_mul(lt->dim, rt->dim));
    }
    sema_error(ctx, at, "invalid operands to '*' for an operator");
    return type_error();
}


Type *sema_check_operator_builtin(SemaCtx *ctx, Node *call, Type **argt, int nargs){
    (void)argt; (void)nargs;
    if (strcmp(call->sval, "expectation") == 0)
        return type_scalar(ctx, SC_COMPLEX, dim_zero());
    return type_operator(ctx, 0, dim_zero());
}

Type *sema_check_user_call(SemaCtx *ctx, Node *funcdef, Type **argt, int nargs, Node *call){
    (void)argt; (void)nargs; (void)call;
    return type_scalar(ctx, sema_scalar_from_name(funcdef->kids[0]->sval), dim_zero());
}