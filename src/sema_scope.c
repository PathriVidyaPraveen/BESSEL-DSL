#include <stdarg.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "sema.h"
// memory
static void *xcalloc(size_t n, size_t size){
    void *p = calloc(n, size);
    if(!p){
        fprintf(stderr, "out of memory\n"); exit(2);
    }
    return p;
}

static void *xrealloc(void *p, size_t size){
    p = realloc(p, size);
    if(!p){
        fprintf(stderr, "out of memory\n"); exit(2);
    }
    return p;
}

void *sema_alloc(SemaCtx *ctx, size_t size){
    void *p = xcalloc(1, size ?size : 1);
    if(ctx->n_allocs == ctx->cap_allocs){
        ctx->cap_allocs = ctx->cap_allocs ? 2 * ctx->cap_allocs : 64;
        ctx->allocs = xrealloc(ctx->allocs, (size_t)ctx->cap_allocs * sizeof *ctx->allocs);
    }
    ctx->allocs[ctx->n_allocs++] = p;
    return p;
}

char *sema_strdup(SemaCtx *ctx, const char *s){
    size_t n = strlen(s) + 1;
    char *p = sema_alloc(ctx, n);
    memcpy(p,s,n);
    return p;
}

void nodelist_add(SemaCtx *ctx, NodeList *l, Node *n){
    (void)ctx;
    if(l->n == l->cap){
        l->cap = l->cap ?2* l->cap: 8;
        l->items = xrealloc(l->items,(size_t)l->cap * sizeof *l->items);
    }
    l->items[l->n++] = n;
}

// diagnostics
static void report(SemaCtx *ctx, const Node *at, const char *what, const char *fmt, va_list ap){
    if (at){
        fprintf(stderr, "%s:%d:%d: %s: ", ctx->filename, at->line, at->column, what);
    }
    else{
        fprintf(stderr, "%s: %s: ", ctx->filename, what);
    }
    vfprintf(stderr, fmt,ap);
    fputc('\n',stderr);
}

static size_t hash_msg(const char *s){
    size_t h = 2166136261u;
    for(; *s; s++){
        h ^= (unsigned char)*s; h *= 16777619u;
    }
    return h;
}

void sema_error(SemaCtx *ctx, const Node *at, const char *fmt, ...){
    char msg[1024];
    va_list ap;
    va_start(ap,fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    size_t h = hash_msg(msg);
    for(int k = 0; k < ctx->n_err_keys; k++){
        if(ctx->err_keys[k].at == at && ctx->err_keys[k].hash == h){
            return;
        }
    }
    if(ctx->n_err_keys == ctx->cap_err_keys){
        ctx->cap_err_keys = ctx->cap_err_keys ? 2 * ctx->cap_err_keys : 16;
        ctx->err_keys = xrealloc(ctx->err_keys, (size_t)ctx->cap_err_keys * sizeof *ctx->err_keys);
    }
    ctx->err_keys[ctx->n_err_keys].at = at;
    ctx->err_keys[ctx->n_err_keys].hash = h;
    ctx->n_err_keys++;
    if(at){
        fprintf(stderr, "%s:%d:%d: error: %s\n", ctx->filename, at->line, at->column, msg);
    }
    else{
        fprintf(stderr, "%s: error: %s\n", ctx->filename, msg);
    }
    ctx->errors++;
    if(at){
        sema_mark_error(ctx, at);
    }
}

void sema_warning(SemaCtx *ctx, const Node *at, const char *fmt, ...){
    va_list ap;
    va_start(ap,fmt);
    report(ctx, at,"warning", fmt, ap);
    va_end(ap);
    ctx->warnings++;
}

// Side Table

typedef struct {
    const Node *key; // NULL means empty slot
    Type *type; // static type of node
    Symbol *symbol;  // symbol a name use resolve to
    int error; // 1 if an error was reported at this node
} SemaInfo;

struct SemaInfoTable {
    SemaInfo *slots;
    size_t cap;
    size_t used;
};

static size_t hash_ptr(const void *p){
    uintptr_t x = (uintptr_t)p;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (size_t)x;
}

static SemaInfoTable *info_new(void){
    SemaInfoTable *t = xcalloc(1,sizeof *t);
    t->cap = 256;
    t->slots = xcalloc(t->cap, sizeof *t->slots);
    return t;
}

static void info_free(SemaInfoTable *t){
    if(!t){
        return;
    }
    free(t->slots);
    free(t);
}

static SemaInfo *info_slot(SemaInfoTable *t, const Node *key, int create){
    if(create && 4 * (t->used + 1) > 3 * t->cap){ 
        SemaInfo *old = t->slots;
        size_t oldcap = t->cap;
        t->cap *= 2;
        t->slots = xcalloc(t->cap, sizeof *t->slots);
        for(size_t k = 0; k < oldcap; k++){
            if(!old[k].key){
                continue;
            }
            size_t j = hash_ptr(old[k].key) & (t->cap - 1);
            while (t->slots[j].key) j = (j + 1) & (t->cap - 1);
            t->slots[j] = old[k];
        }
        free(old);
    }
    size_t j = hash_ptr(key) & (t->cap - 1);
    while(t->slots[j].key){
        if(t->slots[j].key == key){
            return &t->slots[j];
        }
        j = (j+1) & (t->cap - 1);
    }
    if(!create){
        return NULL;
    }
    t->slots[j].key = key;
    t->used++;
    return &t->slots[j];
}

void sema_set_type(SemaCtx *ctx, const Node *n, Type *ty){
    if(n){
        info_slot(ctx->info, n, 1)->type = ty;
    }
}

Type *sema_get_type(SemaCtx *ctx, const Node *n){
    SemaInfo *s = n ? info_slot(ctx->info, n, 0) : NULL;
    return s ? s->type : NULL;
}

void sema_set_symbol(SemaCtx *ctx, const Node *n, Symbol *sym){
    if(n){
        info_slot(ctx->info, n, 1)->symbol = sym;
    }
}

Symbol *sema_get_symbol(SemaCtx *ctx, const Node *n){
    SemaInfo *s = n ? info_slot(ctx->info, n, 0) : NULL;
    return s ? s->symbol : NULL;
}

void sema_mark_error(SemaCtx *ctx, const Node *n){
    if(n){
        info_slot(ctx->info, n, 1)->error = 1;
    }
}

int sema_has_error(SemaCtx *ctx, const Node *n){
    SemaInfo *s = n ? info_slot(ctx->info, n, 0) : NULL;
    return s ? s->error : 0;
}

void sema_info_init(SemaCtx *ctx){
    ctx->info = info_new(); 
}
void sema_info_destroy(SemaCtx *ctx){
    info_free(ctx->info); ctx->info = NULL; 
}

// scopes

struct Scope {
    ScopeKind kind;
    Symbol  **slots;// open addressing hash table keyed by name
    int cap; 
    int n; // no of symbols in this scope
    Scope *parent;
};

static size_t hash_name(const char *s){ 
    size_t h = 2166136261u;
    for(; *s; s++){
        h ^= (unsigned char)*s; h *= 16777619u;
    }
    return h;
}

void sema_scope_push(SemaCtx *ctx, ScopeKind kind){
    Scope *s = sema_alloc(ctx, sizeof *s);
    s->kind = kind;
    s->parent = ctx->scope;
    ctx->scope = s;
}

void sema_scope_pop(SemaCtx *ctx){
    Scope *s = ctx->scope;
    if(!s){
         return;
    }
    ctx->scope = s->parent;
    free(s->slots);
    s->slots = NULL;
    s->cap = s->n = 0;
}

ScopeKind sema_scope_kind(const SemaCtx *ctx){
    return ctx->scope ? ctx->scope->kind : SCOPE_PREDEFINED;
}

void sema_scope_pop_all(SemaCtx *ctx){
    while(ctx->scope){
        sema_scope_pop(ctx);
    }
}

static Symbol *scope_find(const Scope *s, const char *name){
    if(s->cap == 0) return NULL;
    size_t j = hash_name(name) & (size_t)(s->cap - 1);
    while (s->slots[j]){
        if (strcmp(s->slots[j]->name, name) == 0) return s->slots[j];
        j = (j + 1) & (size_t)(s->cap - 1);
    }
    return NULL;
}

static void scope_insert(Symbol **slots, int cap, Symbol *sym){
    size_t j = hash_name(sym->name) & (size_t)(cap - 1);
    while(slots[j]){
        j = (j + 1) & (size_t)(cap - 1);
    }
    slots[j] = sym;
}

static void scope_add(Scope *s, Symbol *sym){
    if(4 * (s->n + 1) > 3 * s->cap){
        int newcap = s->cap ? 2 * s->cap : 16;
        Symbol **slots = xcalloc((size_t)newcap, sizeof *slots);
        for(int k = 0; k < s->cap; k++){
            if(s->slots[k]){
                scope_insert(slots, newcap, s->slots[k]);
            }
        }
        free(s->slots);
        s->slots = slots;
        s->cap = newcap;
    }
    scope_insert(s->slots, s->cap, sym);
    s->n++;
}

static Scope *bottom_scope(const SemaCtx *ctx){
    Scope *s = ctx->scope;
    while(s && s->parent){
        s = s->parent;
    }
    return s;
}

// name tables

static const char *const reserved_names[] = { "t", "time" };

static const char *const builtin_calls[] = {
    "abs", "min", "max", "floor", "ceil", "sqrt", "pow", "exp", "log", "log10",
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh",
    "tanh", "imag", "arg", "conj", "real",
    "kinetic", "potential", "momentum", "position", "laplacian", "gradient",
    "ddt", "commutator", "expectation", "integrate"
};

#define COUNT(a) ((int)(sizeof(a) / sizeof((a)[0])))

int sema_is_reserved_name(const char *name){
    for (int k = 0; k < COUNT(reserved_names); k++){
        if (strcmp(name, reserved_names[k]) == 0){
            return 1;
        }
}
    return 0;
}

int sema_is_predefined_name(const char *name){
    return strcmp(name, "i") == 0 || strcmp(name, "E") == 0 || strcmp(name, "sigma_x") == 0 || strcmp(name, "sigma_y") == 0 || strcmp(name, "sigma_z") == 0;
}

int sema_is_builtin_call(const char *name) {
    for (int k = 0; k < COUNT(builtin_calls); k++){
        if (strcmp(name, builtin_calls[k]) == 0) return 1;
    }
    return 0;
}

const char *sema_symkind_name(SymKind k) {
    switch (k) {
    case SYM_VAR:return "variable";
    case SYM_PARAM:return "parameter";
    case SYM_FUNC:return "function";
    case SYM_COORD: return "coordinate";
    case SYM_FIELD: return "field";
    case SYM_OPERATOR:return "operator";
    case SYM_OBSERVABLE: return "observable";
    case SYM_IMAG_UNIT: return "imaginary unit";
    case SYM_EIGENVALUE: return "eigenvalue";
    case SYM_PAULI: return "Pauli operator";
    }
    return "name";
}

void sema_declare_predefined(SemaCtx *ctx) {
    static const struct { const char *name; SymKind kind; } pre[] = {
        { "i",SYM_IMAG_UNIT},
        { "E",SYM_EIGENVALUE},
        { "sigma_x", SYM_PAULI},
        { "sigma_y", SYM_PAULI},
        { "sigma_z", SYM_PAULI},
    };
    for(int k = 0; k < COUNT(pre); k++){
        Symbol *s = sema_alloc(ctx, sizeof *s);
        s->name = pre[k].name;
        s->kind = pre[k].kind;
        s->is_global = 1;
        scope_add(ctx->scope, s);
    }
}

// declaration

Symbol *sema_declare(SemaCtx *ctx, const char *name, SymKind kind, Node *decl, Type *type) {
    if (sema_is_reserved_name(name)){
        sema_error(ctx, decl, "'%s' is reserved and cannot be used as a name (BESSEL has no time variable)", name);
        return NULL;
    }
    if (strcmp(name, "i") == 0 && ctx->scope->kind == SCOPE_FOR) {
        sema_error(ctx, decl, "'i' is the imaginary unit and cannot be used as a loop variable");
        return NULL;
    }
    if (sema_is_predefined_name(name)) {
        Symbol *pre = scope_find(bottom_scope(ctx), name);
        sema_error(ctx, decl, "'%s' is predefined (%s) and cannot be redeclared",name, pre ? sema_symkind_name(pre->kind) : "built-in");
        return NULL;
    }
    Symbol *prev = scope_find(ctx->scope, name);
    if(prev){
        if(prev->decl){
            sema_error(ctx, decl, "redeclaration of '%s' (previously declared as a %s at %d:%d)", name, sema_symkind_name(prev->kind),prev->decl->line, prev->decl->column);
        }
        else{
            sema_error(ctx, decl, "redeclaration of '%s'", name);
        }
        return NULL;
    }
    Symbol *s = sema_alloc(ctx, sizeof *s);
    s->name = name;
    s->kind = kind;
    s->decl = decl;
    s->type = type;
    s->is_global = (ctx->scope->kind == SCOPE_GLOBAL);
    scope_add(ctx->scope, s);
    return s;
}

// lookup and resolution

Symbol *sema_lookup(SemaCtx *ctx, const char *name){
    for(Scope *s = ctx->scope; s; s = s->parent) {
        Symbol *sym = scope_find(s, name);
        if(sym){
            return sym;
        }
    }
    return NULL;
}

static int already_reported(SemaCtx *ctx, const char *name){
    for (int k = 0; k < ctx->n_reported; k++){
        if (strcmp(ctx->reported[k], name) == 0) return 1;
    }
    if(ctx->n_reported == ctx->cap_reported){
        ctx->cap_reported = ctx->cap_reported ? 2 * ctx->cap_reported : 16;
        ctx->reported = xrealloc(ctx->reported,(size_t)ctx->cap_reported * sizeof *ctx->reported);
    }
    ctx->reported[ctx->n_reported++] = name;
    return 0;
}

static const char *declared_name(const Node *n){
    switch (n->kind) {
    case K_VAR_DECL: case K_FUNC_DEF: case K_DOMAIN: case K_FIELD:
    case K_OPERATOR: case K_OBSERVABLE:
        return n->sval;
    default:
        return NULL;
    }
}

static Node *prescan_find(SemaCtx *ctx, const char *name){
    for(int k = 0; k < ctx->prescan.n; k++){
        const char *d = declared_name(ctx->prescan.items[k]);
        if (d && strcmp(d, name) == 0){
            return ctx->prescan.items[k];
        }
    }
    return NULL;
}

static void report_unresolved(SemaCtx *ctx, const char *name, const Node *use) {
    if(already_reported(ctx, name)){
        sema_mark_error(ctx, use);
        return;
    }
    if(sema_is_reserved_name(name)){
        sema_error(ctx, use, "'%s' is reserved; BESSEL has no time variable in expressions", name);
        return;
    }
    if(ctx->context == SCTX_FUNCTION && ctx->current_function && strcmp(name, ctx->current_function) == 0){
        sema_error(ctx, use, "recursive call to '%s' is not allowed", name);
        return;
    }
    Node *later = prescan_find(ctx, name);
    if(later && later == ctx->current_item){
        sema_error(ctx, use, "'%s' is used in its own declaration", name);
        return;
    }
    if(later){
        sema_error(ctx, use, "'%s' is used before its declaration at %d:%d; forward references are not allowed",name, later->line, later->column);
        return;
    }
    sema_error(ctx, use, "undeclared name '%s'", name);
}

static int hidden_in_functions(SymKind k){
    return k == SYM_COORD || k == SYM_FIELD || k == SYM_OPERATOR ||k == SYM_OBSERVABLE || k == SYM_PAULI || k == SYM_EIGENVALUE;
}

Symbol *sema_resolve(SemaCtx *ctx, const char *name, const Node *use){
    Symbol *sym = sema_lookup(ctx, name);
    if(!sym){
        report_unresolved(ctx, name, use);
        return NULL;
    }

    if(ctx->context == SCTX_FUNCTION && sym->is_global && hidden_in_functions(sym->kind)){
        sema_error(ctx, use, "%s '%s' is not visible inside a function body",sema_symkind_name(sym->kind), name);
        return NULL;
    }

    if(sym->kind == SYM_EIGENVALUE &&!(ctx->eq_class && strcmp(ctx->eq_class, "TISE") == 0)){
        sema_error(ctx, use, "'E' can only be used inside a TISE equation body");
        return NULL;
    }

    sema_set_symbol(ctx, use, sym);
    return sym;
}

// functions
void sema_begin_function(SemaCtx *ctx, Node *funcdef){
    if(ctx->n_fn_stack == ctx->cap_fn_stack){
        ctx->cap_fn_stack = ctx->cap_fn_stack ? 2 * ctx->cap_fn_stack : 4;
        ctx->fn_stack = xrealloc(ctx->fn_stack, (size_t)ctx->cap_fn_stack * sizeof *ctx->fn_stack);
    }
    SemaFnFrame *fr = &ctx->fn_stack[ctx->n_fn_stack++];
    fr->scope = ctx->scope;
    fr->context = ctx->context;
    fr->current_function = ctx->current_function;

    Scope *g = ctx->scope;
    while(g && g->kind != SCOPE_GLOBAL){
        g = g->parent;
    }
    if(g){
        ctx->scope = g;
    }
    sema_scope_push(ctx, SCOPE_FUNCTION);
    ctx->context = SCTX_FUNCTION;
    ctx->current_function = funcdef ? funcdef->sval : NULL;
}

void sema_end_function(SemaCtx *ctx){
    while(ctx->scope && ctx->scope->kind != SCOPE_FUNCTION){
        sema_scope_pop(ctx);
    }
    sema_scope_pop(ctx);
    if(ctx->n_fn_stack > 0){
        SemaFnFrame *fr = &ctx->fn_stack[--ctx->n_fn_stack];
        ctx->scope = fr->scope;
        ctx->context = fr->context;
        ctx->current_function = fr->current_function;
    }
    else{
        ctx->context = SCTX_GLOBAL;
        ctx->current_function = NULL;
    }
}
