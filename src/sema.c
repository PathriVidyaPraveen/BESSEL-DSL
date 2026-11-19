#include <stdlib.h>
#include <string.h>

#include "sema.h"

SemaCtx *sema_create(Node *root, const char *filename){
    SemaCtx *ctx = calloc(1, sizeof *ctx);
    if(!ctx){
        fprintf(stderr, "out of memory\n"); exit(2);
    }
    ctx->root = root;
    ctx->filename = filename;
    ctx->context = SCTX_GLOBAL;

    sema_info_init(ctx);
    sema_scope_push(ctx, SCOPE_PREDEFINED);
    sema_declare_predefined(ctx);
    sema_scope_push(ctx, SCOPE_GLOBAL); 
    return ctx;
}

static void nodelist_free(NodeList *l){
    free(l->items);
    l->items = NULL;
    l->n = l->cap = 0;
}

void sema_destroy(SemaCtx *ctx){
    if(!ctx){
        return;
    }
    sema_scope_pop_all(ctx);
    NodeList *lists[] = {
        &ctx->domains, &ctx->fields, &ctx->initials, &ctx->equations,
        &ctx->boundaries, &ctx->evolves, &ctx->symmetries, &ctx->operators,
        &ctx->observables, &ctx->functions, &ctx->globals, &ctx->prescan
    };
    for(size_t k = 0; k < sizeof lists / sizeof lists[0]; k++){
        nodelist_free(lists[k]);
    }
    sema_info_destroy(ctx);
    free(ctx->reported);
    free(ctx->fn_stack);
    free(ctx->err_keys);
    for(int k = 0; k < ctx->n_allocs; k++) {
        free(ctx->allocs[k]);
    }
    free(ctx->allocs);
    free(ctx);
}

const SemProgram *sema_program(const SemaCtx *ctx){
    return ctx->program;
}

// pre scan
static void pass1_prescan(SemaCtx *ctx){
    Node *root = ctx->root;
    for(int k = 0; k < root->nkids; k++){
        Node *item = root->kids[k];
        switch (item->kind) {
        case K_VAR_DECL: case K_FUNC_DEF: case K_DOMAIN: case K_FIELD:
        case K_OPERATOR: case K_OBSERVABLE:
            nodelist_add(ctx, &ctx->prescan, item);
            break;
        default:
            break;
        }
    }
    ctx->dimensioned = sema_scan_unit_mode(ctx, root);
}

// top to bottom walk
static int has_dims(const Node *decl){
    for (int k = 0; k < decl->nkids; k++){
        if (decl->kids[k]->kind == K_DIM_LIST){
            return decl->kids[k]->nkids > 0;
        }
    }

    return 0;
}

static void check_item(SemaCtx *ctx, Node *item){
    Type *t = NULL;
    Symbol *s = NULL;
    ctx->current_item = item;
    ctx->context = SCTX_GLOBAL;
    ctx->n_reported = 0;
    switch (item->kind){
    case K_VAR_DECL:
        t = sema_check_var_decl(ctx, item);
        s = sema_declare(ctx, item->sval, SYM_VAR, item, t);
        if (s) s->is_array = has_dims(item);
        nodelist_add(ctx, &ctx->globals, item);
        break;

    case K_FUNC_DEF:
        t = sema_check_func_def(ctx, item);
        ctx->context = SCTX_GLOBAL;
        sema_declare(ctx, item->sval, SYM_FUNC, item, t);
        nodelist_add(ctx, &ctx->functions, item);
        break;

    case K_DOMAIN:
        t = sema_check_domain(ctx, item);
        sema_declare(ctx, item->sval, SYM_COORD, item, t);
        nodelist_add(ctx, &ctx->domains, item);
        break;

    case K_FIELD:
        t = sema_check_field(ctx, item);
        sema_declare(ctx, item->sval, SYM_FIELD, item, t);
        nodelist_add(ctx, &ctx->fields, item);
        break;

    case K_INITIAL:
        ctx->context = SCTX_PHYSICS;
        sema_check_initial(ctx, item);
        nodelist_add(ctx, &ctx->initials, item);
        break;

    case K_EQ_DECL:
        ctx->context = SCTX_PHYSICS;
        ctx->eq_class = item->sval;
        sema_check_equation(ctx, item);
        ctx->eq_class = NULL;
        nodelist_add(ctx, &ctx->equations, item);
        break;

    case K_BOUNDARY:
        ctx->context = SCTX_PHYSICS;
        sema_check_boundary(ctx, item);
        nodelist_add(ctx, &ctx->boundaries, item);
        break;

    case K_EVOLVE:
        ctx->context = SCTX_PHYSICS;
        sema_check_evolve(ctx, item);
        nodelist_add(ctx, &ctx->evolves, item);
        break;

    case K_SYMMETRY:
        ctx->context = SCTX_PHYSICS;
        sema_check_symmetry(ctx, item);
        nodelist_add(ctx, &ctx->symmetries, item);
        break;

    case K_OPERATOR:
        ctx->context = SCTX_PHYSICS;
        t = sema_check_operator(ctx, item);
        sema_declare(ctx, item->sval, SYM_OPERATOR, item, t);
        nodelist_add(ctx, &ctx->operators, item);
        break;

    case K_OBSERVABLE:
        ctx->context = SCTX_PHYSICS;
        t = sema_check_observable(ctx, item);
        sema_declare(ctx, item->sval, SYM_OBSERVABLE, item, t);
        nodelist_add(ctx, &ctx->observables, item);
        break;

    case NK_ERROR:
        break;

    default:
        sema_error(ctx, item, "internal: unexpected top-level node '%s'",item->name ? item->name : "?");
        break;
    }
    if(sema_scope_kind(ctx) != SCOPE_GLOBAL){
        sema_error(ctx, item, "internal: a checker left a scope open");
        while (sema_scope_kind(ctx) != SCOPE_GLOBAL){
            sema_scope_pop(ctx);
        }
    }
    ctx->context = SCTX_GLOBAL;
    ctx->current_item = NULL;
    ctx->current_function = NULL;
}

static void pass2_walk(SemaCtx *ctx){
    Node *root = ctx->root;
    for (int k = 0; k < root->nkids; k++){
        check_item(ctx, root->kids[k]);
    }
}

// program record
static int declared_arity(const Node *field){
    for (int k = 0; k < field->nkids; k++) {
        const Node *d = field->kids[k];
        if (d->kind == K_DIM_LIST && d->nkids > 0 && d->kids[0]->kind == K_INT_LIT){
            return (int)d->kids[0]->ival;
        }
    }
    return 1;
}

static const char *declared_scalar(const Node *field){
    for (int k = 0; k < field->nkids; k++)
        if (field->kids[k]->kind == K_TYPE) {
            
            return field->kids[k]->sval;
        }
    return NULL;
}

static Node *find_by_name(const NodeList *l, const char *name) {
    for (int k = 0; k < l->n; k++){
        if (l->items[k]->sval && strcmp(l->items[k]->sval, name) == 0){
            return l->items[k];
        }
    }
    return NULL;
}

static SemBoundaryKind boundary_kind(const Node *b){
    if(b->nkids == 0){
        return SEM_BND_NONE;
    }
    switch (b->kids[0]->kind){
    case K_BND_PERIODIC: return SEM_BND_PERIODIC;
    case K_BND_DIRICHLET: return SEM_BND_DIRICHLET;
    case K_BND_ABSORB: return SEM_BND_ABSORBING;
    default: return SEM_BND_NONE;
    }
}

static void build_program(SemaCtx *ctx){
    SemProgram *p = sema_alloc(ctx, sizeof *p);
    p->dimensioned = ctx->dimensioned;
    p->n_axes = ctx->domains.n;
    p->axes = sema_alloc(ctx, (size_t)p->n_axes * sizeof *p->axes);
    for(int k = 0; k < p->n_axes; k++){
        p->axes[k].name = ctx->domains.items[k]->sval;
        p->axes[k].decl = ctx->domains.items[k];
    }

    p->n_fields = ctx->fields.n;
    p->fields = sema_alloc(ctx, (size_t)p->n_fields * sizeof *p->fields);
    for(int k = 0; k < p->n_fields; k++){
        Node *f = ctx->fields.items[k];
        p->fields[k].name = f->sval;
        p->fields[k].decl = f;
        p->fields[k].scalar = declared_scalar(f);
        p->fields[k].arity = declared_arity(f);
        p->fields[k].initial = find_by_name(&ctx->initials, f->sval);
        Symbol *fs = sema_lookup(ctx, f->sval);
        if(fs && fs->kind == SYM_FIELD && fs->type){
            const char *scalar = p->fields[k].scalar;
            int arity = p->fields[k].arity;
            double dim[7] = {0};
            if(sema_type_field_info(fs->type, &scalar, &arity, dim)){
                p->fields[k].scalar = scalar;
                p->fields[k].arity = arity;
                memcpy(p->fields[k].dim, dim, sizeof dim);
            }
        }
    }

    p->n_operators = ctx->operators.n;
    p->operators = sema_alloc(ctx, (size_t)p->n_operators * sizeof *p->operators);
    for(int k = 0; k < p->n_operators; k++){
        p->operators[k].name = ctx->operators.items[k]->sval;
        p->operators[k].decl = ctx->operators.items[k];
    }

    p->n_observables = ctx->observables.n;
    p->observables = sema_alloc(ctx, (size_t)p->n_observables * sizeof *p->observables);
    for (int k = 0; k < p->n_observables; k++){
        p->observables[k].name = ctx->observables.items[k]->sval;
        p->observables[k].decl = ctx->observables.items[k];
    }

    if(ctx->equations.n > 0){
        p->equation = ctx->equations.items[0];
        p->eq_class = p->equation->sval;
    }
    if(ctx->evolves.n > 0){
        p->evolve = ctx->evolves.items[0];
        p->has_time = 1;
    }
    sema_record_fill_equation(ctx, p);
    Node *b = p->governed ? find_by_name(&ctx->boundaries, p->governed) : NULL;
    if(!b && ctx->boundaries.n > 0){
        b = ctx->boundaries.items[0];
    } 
    if(b){
        p->boundary.decl  = b;
        p->boundary.field = b->sval;
        p->boundary.kind  = boundary_kind(b);
    }
    sema_record_fill_grid(ctx, p);
    ctx->program = p;
}
// driver

int sema_run(SemaCtx *ctx){
    pass1_prescan(ctx);
    pass2_walk(ctx);
    if(!ctx->skip_program_checks){
        sema_program_checks(ctx);
    }
    if(ctx->errors == 0){
        build_program(ctx);
    }
    return ctx->errors;
}

// AST dump

static void dump_rec(SemaCtx *ctx, const Node *n, FILE *out,const char *prefix, int last, int root) {
    if(!root)fprintf(out, "%s%s", prefix, last ? "└── " : "├── ");

    fprintf(out, "%s", n->name ? n->name : "?");
    if (n->sval) fprintf(out, " %s", n->sval);
    if (n->has_ival) fprintf(out, " %lld", (long long)n->ival);
    if (n->has_fval) fprintf(out, " %g", n->fval);
    fprintf(out, "  @%d:%d", n->line, n->column);
    Type *t = sema_get_type(ctx, n);
    if(t){
        char buf[128];
        fprintf(out, "  : %s", type_to_string(t, buf, sizeof buf));
    }
    Symbol *s = sema_get_symbol(ctx, n);
    if(s)fprintf(out, "  -> %s", sema_symkind_name(s->kind));
    fputc('\n', out);
    size_t len = strlen(prefix);
    char *next = malloc(len + 8);
    if(!next){
        fprintf(stderr, "out of memory\n"); exit(2);
    }
    memcpy(next, prefix, len + 1);
    if(!root){
        strcat(next, last ? "   " : "│  ");
    }

    for(int k = 0; k < n->nkids; k++){
        dump_rec(ctx, n->kids[k], out, next, k == n->nkids - 1, 0);
    }
    free(next);
}

void sema_dump_typed_ast(SemaCtx *ctx, FILE *out){
    if (ctx->root){
        dump_rec(ctx, ctx->root, out, "", 1, 1);
    }
}


static void print_dim(const double d[7], FILE *out){
    static const char *const base[7] = { "M", "L", "T", "I", "Theta", "N", "J" };
    int any = 0;
    fputc('[', out);
    for(int k = 0; k < 7; k++){
        if (d[k] == 0.0) continue;
        fprintf(out, "%s%s^%g", any ? " " : "", base[k], d[k]);
        any = 1;
    }
    if (!any) fputs("1", out);
    fputc(']', out);
}

static const char *boundary_name(SemBoundaryKind k){
    switch (k){
    case SEM_BND_PERIODIC: return "periodic";
    case SEM_BND_DIRICHLET: return "dirichlet";
    case SEM_BND_ABSORBING: return "absorbing";
    default: return "none";
    }
}

static const char *term_name(SemTermKind k){
    switch (k){
    case SEM_TERM_KINETIC: return "kinetic";
    case SEM_TERM_POTENTIAL: return "potential";
    case SEM_TERM_NONLINEAR: return "nonlinear";
    }
    return "?";
}

void sema_program_print(const SemProgram *p, FILE *out) {
    if (!p) return;
    fprintf(out, "Program record\n");
    fprintf(out, "  units: %s\n", p->dimensioned ? "dimensioned (SI)" : "natural");

    fprintf(out, "  axes (%d):\n", p->n_axes);
    for(int k = 0; k < p->n_axes; k++){
        fprintf(out, "    %s = [%g, %g] step %g, %ld points\n", p->axes[k].name,p->axes[k].lo, p->axes[k].hi, p->axes[k].step, p->axes[k].npoints);
    }
    fprintf(out, "  fields (%d):\n", p->n_fields);
    for (int k = 0; k < p->n_fields; k++) {
        const SemField *f = &p->fields[k];
        fprintf(out, "    %s : %s[%d]  dim ", f->name,f->scalar ? f->scalar : "?", f->arity);
        print_dim(f->dim, out);
        fprintf(out, "  initial: %s\n", f->initial ? "yes" : "no");
    }

    fprintf(out, "  equation: %s", p->eq_class ? p->eq_class : "none");
    if (p->governed) fprintf(out, ", governs %s, hbar = %g", p->governed,
                             p->has_time ? p->time_hbar : p->hbar);
    fputc('\n', out);
    for (int k = 0; k < p->n_terms; k++){
        fprintf(out, "    term %d: %s, coefficient %g\n", k + 1,term_name(p->terms[k].kind), p->terms[k].value);
    }
    fprintf(out, "  boundary: %s", boundary_name(p->boundary.kind));
    if (p->boundary.field) fprintf(out, " on %s", p->boundary.field);
    if (p->boundary.kind == SEM_BND_DIRICHLET) fprintf(out, ", value %g", p->boundary.value);
    if (p->boundary.kind == SEM_BND_ABSORBING) fprintf(out, ", width %g, strength %g", p->boundary.width, p->boundary.strength);
    fputc('\n', out);
    if (p->has_time){
        fprintf(out, "  time: from %g to %g step %g, %ld steps\n",p->t0, p->t1, p->dt, p->nsteps);
    }
    else{

        fprintf(out, "  time: none\n");
    }

    fprintf(out, "  operators (%d):", p->n_operators);
    for (int k = 0; k < p->n_operators; k++){
        fprintf(out, " %s", p->operators[k].name);
    }
    fputc('\n', out);

    fprintf(out, "  observables (%d):", p->n_observables);
    for (int k = 0; k < p->n_observables; k++){
        fprintf(out, " %s(%s)", p->observables[k].name,p->observables[k].is_field ? "field" : "scalar");
    }
    fputc('\n', out);
}