#ifndef BESSEL_SEMA_H
#define BESSEL_SEMA_H

#include <stddef.h>
#include <stdio.h>
#include "ast.h"
#include "ast_expr.h"
#include "ast_decl.h"
#include "ast_stmt.h"
#include "ast_phys.h"
#include "ast_op.h"

typedef struct Type Type;

typedef enum {
    SYM_VAR, // local or gloabl variable
    SYM_PARAM,// funcn param
    SYM_FUNC,//user defined funcn
    SYM_COORD,// coordinate introduced by domain declaration
    SYM_FIELD,//field
    SYM_OPERATOR, //user declared opeerator
    SYM_OBSERVABLE,//observable
    SYM_IMAG_UNIT, // predefined - i
    SYM_EIGENVALUE, // predefined - E
    SYM_PAULI // predefined sigma_x, sigma_y and sigma_z paulis
} SymKind;

typedef struct Symbol {
    const char *name; // points into AST or static string
    SymKind kind;
    Node *decl;   // declaring node
    Type *type; 
    int is_global; // 1 if declared in global scope
    int is_array; // 1 for array variables and array params
    int has_initial; //fields only
    void *extra;
} Symbol;

typedef enum {
    SCOPE_PREDEFINED,  // i,E,paulis
    SCOPE_GLOBAL, // single global namespace
    SCOPE_FUNCTION, // params and outermost statements of body
    SCOPE_BLOCK, // nested block
    SCOPE_FOR // init declaration of for loop
} ScopeKind;

typedef struct Scope Scope;

typedef enum {
    SCTX_GLOBAL, // glob var intializiers, domain bounds
    SCTX_FUNCTION,// funcn body
    SCTX_PHYSICS
} SemaContext;

// AST nodes list
typedef struct {
    Node **items;
    int n,cap;
} NodeList;


typedef struct {
    const char *name;
    Node *decl;
    double lo,hi,step; // SI val
    long npoints; // from grid rule
} SemAxis;

typedef struct {
    const char *name;
    Node *decl;
    const char *scalar; // int,real,complex,bool
    int arity;//components per grid point
    Node *initial; // initial declaration/NULL
    double dim[7];//dimension
} SemField;

typedef struct {
    const char *name;
    Node *decl;
    int arity;
} SemOperator;

typedef struct {
    const char *name;
    Node *decl;
    int is_field; // 1 if field valued and 0 if scalar
} SemObservable;

typedef enum {
    SEM_BND_NONE,
    SEM_BND_PERIODIC,
    SEM_BND_DIRICHLET,
    SEM_BND_ABSORBING
} SemBoundaryKind;

typedef struct {
    SemBoundaryKind kind;
    const char *field;
    Node *decl;
    double value; // SI dirichlet valye
    double width; // SI absorbing width
    double strength; // SI absorbing strength
} SemBoundary;

typedef enum { 
    SEM_TERM_KINETIC,
    SEM_TERM_POTENTIAL,
    SEM_TERM_NONLINEAR
} SemTermKind;

typedef struct {
    SemTermKind kind;
    Node *coeff; // coeff expr
    double value; // for kinetic / nonlinear terms
} SemTerm;

typedef struct {
    int dimensioned;  // 1 indicates active dimensional check
    SemAxis *axes;int n_axes;
    SemField *fields;int n_fields;
    SemOperator *operators;int n_operators;
    SemObservable *observables;int n_observables;
    const char *eq_class; // TDSE/TISE/GPE
    Node *equation;
    const char *governed;
    double hbar;       // global hbar, used by kinetic(m)
    double time_hbar;  // hbar of i * hbar * ddt(psi) on the TDSE / GPE left-hand side
    SemTerm *terms;int n_terms;
    SemBoundary boundary;
    int has_time;
    Node *evolve;
    double t0, t1, dt;
    long nsteps;
} SemProgram;

typedef struct SemaInfoTable SemaInfoTable;

//caller state saved by sema_begin_function, restored by sema_end_function
typedef struct {
    Scope *scope;
    SemaContext context;
    const char *current_function;
} SemaFnFrame;

// 1 reported error used to drop exact repeats when a body is re-checked
typedef struct {
    const Node *at;
    size_t hash; // hash of formatted message
} SemaErrKey;

typedef struct SemaCtx {
    const char *filename;
    Node *root;
    int errors; // no of reported semantic errors
    int warnings;
    int dimensioned; // result of unit mode scan
    int skip_program_checks; // 1 skips pass3 whole program rules (unit test files)
    SemaContext context;
    Node *current_item;  // top level item
    const char *current_function;  // name of funcn checked
    const char *eq_class; // eqn class checked
    NodeList domains, fields, initials, equations, boundaries, evolves, symmetries, operators, observables, functions, globals;
    Scope *scope;
    SemaInfoTable *info; 
    NodeList prescan;
    const char   **reported; 
    int n_reported, cap_reported;
    void **allocs; 
    int n_allocs, cap_allocs;
    SemProgram  *program;
    SemaFnFrame *fn_stack; // nested function checks
    int n_fn_stack, cap_fn_stack;
    SemaErrKey *err_keys; // errors already printed
    int n_err_keys, cap_err_keys;
} SemaCtx;


// create context for aprsed prog root
SemaCtx *sema_create(Node *root, const char *filename);

// run 3 passes
int sema_run(SemaCtx *ctx);

// record for next phase
const SemProgram *sema_program(const SemaCtx *ctx);

// ast print
void sema_dump_typed_ast(SemaCtx *ctx, FILE *out);

// print program record
void sema_program_print(const SemProgram *p, FILE *out);

// release everything phase allocated
void sema_destroy(SemaCtx *ctx);

void sema_error(SemaCtx *ctx, const Node *at, const char *fmt, ...)
    __attribute__((format(printf, 3, 4)));

void sema_warning(SemaCtx *ctx, const Node *at, const char *fmt, ...)
    __attribute__((format(printf, 3, 4)));

void sema_mark_error(SemaCtx *ctx, const Node *n);
int  sema_has_error(SemaCtx *ctx, const Node *n);

void *sema_alloc(SemaCtx *ctx, size_t size); 
char *sema_strdup(SemaCtx *ctx, const char *s);

void nodelist_add(SemaCtx *ctx, NodeList *l, Node *n);

// side table

// attach or read type of node
void sema_set_type(SemaCtx *ctx, const Node *n, Type *t);
Type *sema_get_type(SemaCtx *ctx, const Node *n);
void sema_set_symbol(SemaCtx *ctx, const Node *n, Symbol *s);
Symbol *sema_get_symbol(SemaCtx *ctx, const Node *n);
// scopes and symbols
void sema_scope_push(SemaCtx *ctx, ScopeKind kind);
void sema_scope_pop(SemaCtx *ctx);
ScopeKind sema_scope_kind(const SemaCtx *ctx);

// declare name in current scope
Symbol *sema_declare(SemaCtx *ctx, const char *name, SymKind kind, Node *decl, Type *type);
Symbol *sema_lookup(SemaCtx *ctx, const char *name);
Symbol *sema_resolve(SemaCtx *ctx, const char *name, const Node *use);
void sema_begin_function(SemaCtx *ctx, Node *funcdef);
void sema_end_function(SemaCtx *ctx);
// boolean funcns for names
int sema_is_reserved_name(const char *name);
int sema_is_predefined_name(const char *name);
int sema_is_builtin_call(const char *name); 

const char *sema_symkind_name(SymKind k);
void sema_info_init(SemaCtx *ctx);
void sema_info_destroy(SemaCtx *ctx);
void sema_declare_predefined(SemaCtx *ctx);
void sema_scope_pop_all(SemaCtx *ctx);

int sema_scan_unit_mode(SemaCtx *ctx, Node *program);
const char *type_to_string(const Type *t, char *buf, size_t size);
int sema_type_field_info(const Type *t, const char **scalar, int *arity, double dim[7]);
Type *sema_check_expr(SemaCtx *ctx, Node *expr);
Type *sema_check_var_decl(SemaCtx *ctx, Node *decl);
Type *sema_check_func_def(SemaCtx *ctx, Node *funcdef);
void  sema_check_stmt(SemaCtx *ctx, Node *stmt);
Type *sema_check_domain(SemaCtx *ctx, Node *domain);
Type *sema_check_field(SemaCtx *ctx, Node *field);
void  sema_check_initial(SemaCtx *ctx, Node *initial);
void  sema_check_boundary(SemaCtx *ctx, Node *boundary);
void  sema_check_evolve(SemaCtx *ctx, Node *evolve);
void  sema_check_symmetry(SemaCtx *ctx, Node *symmetry);
// prog level checks in pass3
void  sema_program_checks(SemaCtx *ctx);
void  sema_record_fill_grid(SemaCtx *ctx, SemProgram *p);

void  sema_check_equation(SemaCtx *ctx, Node *equation);
Type *sema_check_operator(SemaCtx *ctx, Node *op);
Type *sema_check_observable(SemaCtx *ctx, Node *obs);
void  sema_record_fill_equation(SemaCtx *ctx, SemProgram *p);

#define DIM_N 7
// exponent vector with 7 SI base dimensions order is  M L T I Theta N J 

typedef struct { double e[DIM_N]; } Dim;

typedef enum { SC_NONE = 0, SC_INT, SC_REAL, SC_COMPLEX, SC_BOOL } ScalarKind;

typedef enum {
    TY_ERROR = 0,   
    TY_VALUE,       
    TY_ARRAY,
    TY_FIELD,
    TY_OPERATOR,
    TY_FUNCTION

} TypeKind;

#define TYPE_MAX_RANK 8

struct Type {
    TypeKind   kind;
    ScalarKind scalar;  // scalar type for value, or return type for functions
    int        arity;   // this shows number of components, operator inputs or function parameters

    Dim        dim;
    int        rank;   
    int        shape[TYPE_MAX_RANK];
};

// this stores the value and type informatino of a constant expression
typedef struct {
    ScalarKind scalar;
    int64_t    i;        
    double     re, im;   // real, imaginary parts of the value
    Dim        dim;
    int        zero_lit; // keep this 1 when the expression is literal zero like 0/0.0
} ConstVal;

// dimensions
Dim dim_zero(void);
Dim   dim_base(int idx);

int  dim_is_zero(Dim d);
int  dim_eq(Dim a,Dim b);

Dim  dim_mul(Dim a,Dim b);
Dim  dim_div(Dim a,Dim b);
Dim  dim_pow(Dim a,double n);
Dim  dim_sqrt(Dim a);

const char *dim_to_string(Dim d,  char *buf, size_t size);

//type constructors 
Type *type_error(void);
Type *type_scalar(SemaCtx *ctx, ScalarKind s, Dim d);
Type *type_array(SemaCtx *ctx, ScalarKind s, Dim d, int rank, const int *shape);
Type *type_field(SemaCtx *ctx, ScalarKind s, int arity, Dim d);
Type *type_operator(SemaCtx *ctx, int arity, Dim d);
Type *type_function(SemaCtx *ctx, ScalarKind ret, int nparams);

int   type_is_error(const Type *t);
int   type_equal(const Type *a, const Type *b);
const char *scalar_name(ScalarKind s);

// promotion rules:  int -> real -> complex
int        sema_is_numeric_scalar(ScalarKind s);
ScalarKind sema_promote(ScalarKind a, ScalarKind b);   
int        sema_can_promote(ScalarKind from, ScalarKind to);
int        sema_is_zero_literal(const Node *e);

// checking whether two dimensions are compatible, literal zero cna match any dimension
int        sema_dim_compatible(SemaCtx *ctx, Dim a, const Node *an, Dim b, const Node *bn);

// units and constants 
int   sema_eval_unit(SemaCtx *ctx, const Node *unit, double *scale, Dim *dim);
int   sema_const_info(const char *name, double *value, Dim *dim);
Type *sema_check_const(SemaCtx *ctx, Node *c);   /* K_CONST */
Type *sema_check_annot(SemaCtx *ctx, Node *a);   /* K_ANNOT */

// this is for compile-time evaluation, and it returns 1 if constant and 0 if not 
int sema_const_eval(SemaCtx *ctx, Node *e, ConstVal *out);
int sema_const_int (SemaCtx *ctx, Node *e, int64_t *out);
int sema_const_real(SemaCtx *ctx, Node *e, double *out, Dim *dim); 

// Convert scalar type names and check binary operators, built-in operator calls, and user-defined function calls
ScalarKind sema_scalar_from_name(const char *name);
Type *sema_operator_binop(SemaCtx *ctx, Node *at, const char *op, Type *lt, Type *rt);          
Type *sema_check_operator_builtin(SemaCtx *ctx, Node *call, Type **argt, int nargs);            
Type *sema_check_user_call(SemaCtx *ctx, Node *funcdef, Type **argt, int nargs, Node *call);    

#endif