#ifndef BESSEL_FRONTEND_H
#define BESSEL_FRONTEND_H

#include <stdio.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BesselFrontend BesselFrontend;

//parses the file and performs semantic analysis
//status: 0 = success, 1 = file or syntax error, 3 = semantic error
//returns NULL if an error occurs
BesselFrontend *bessel_frontend_open(const char *path, int *status);
void bessel_frontend_print_stencil(const BesselFrontend *fe, FILE *out);
void bessel_frontend_close(BesselFrontend *fe);

/* ============================================================================
 * AST ACCESSORS FOR MLIRGEN
 * ========================================================================= */

/* --- Module: functions --- */
size_t bessel_module_num_functions(const BesselFrontend *fe);
const void *bessel_module_function_at(const BesselFrontend *fe, size_t i);

/* --- Module: global scalar constants (globals with a constant initializer,
 *     e.g. `real mass = 1.0;`). Kind: 0 = int, 1 = real, 2 = complex,
 *     3 = bool; a complex value is value + i * value_im. --- */
size_t bessel_num_globals(const BesselFrontend *fe);
const char *bessel_global_name(const BesselFrontend *fe, size_t i);
int bessel_global_kind(const BesselFrontend *fe, size_t i);
double bessel_global_value(const BesselFrontend *fe, size_t i);
double bessel_global_value_im(const BesselFrontend *fe, size_t i);

/* --- Module: global arrays (`complex R[2][2] = {...};`), as declaration
 *     nodes (read them with the declaration accessors below). --- */
size_t bessel_num_global_arrays(const BesselFrontend *fe);
const void *bessel_global_array_at(const BesselFrontend *fe, size_t i);

/* --- Module: top-level physics items, in source order --- */
enum {
  BESSEL_ITEM_OTHER = -1,
  BESSEL_ITEM_DOMAIN = 0,
  BESSEL_ITEM_FIELD = 1,
  BESSEL_ITEM_INITIAL = 2,
  BESSEL_ITEM_OPERATOR = 3,
  BESSEL_ITEM_OBSERVABLE = 4,
  BESSEL_ITEM_EQUATION = 5,
  BESSEL_ITEM_BOUNDARY = 6,
  BESSEL_ITEM_EVOLVE = 7
};
size_t bessel_module_num_items(const BesselFrontend *fe);
const void *bessel_module_item_at(const BesselFrontend *fe, size_t i);
int bessel_item_kind(const void *item);

/* --- Whole-program data from semantic analysis / StencilIR --- */
size_t bessel_num_axes(const BesselFrontend *fe);
const char *bessel_axis_name(const BesselFrontend *fe, size_t i);
double bessel_axis_lo(const BesselFrontend *fe, size_t i);
double bessel_axis_step(const BesselFrontend *fe, size_t i);
int64_t bessel_axis_points(const BesselFrontend *fe, size_t i); /* grid points N */
int bessel_axis_periodic(const BesselFrontend *fe, size_t i);
double bessel_hbar(const BesselFrontend *fe);      /* global hbar, used by kinetic(m) */
double bessel_time_hbar(const BesselFrontend *fe); /* hbar of i * hbar * ddt(psi) */
/* 1 if the observable named `name` is field-valued, 0 if scalar, -1 if unknown */
int bessel_observable_is_field(const BesselFrontend *fe, const char *name);
double bessel_cell_volume(const BesselFrontend *fe); /* product of axis steps */

/* Field element kind (0 int, 1 real, 2 complex, 3 bool) and arity; -1 if unknown. */
int bessel_field_scalar_kind(const BesselFrontend *fe, const char *name);
int bessel_field_arity(const BesselFrontend *fe, const char *name);
const char *bessel_governed_field(const BesselFrontend *fe);
const char *bessel_equation_class(const BesselFrontend *fe); /* "TDSE" / "TISE" / "GPE" */

/* Boundary: 0 none, 1 periodic, 2 dirichlet, 3 absorbing. */
int bessel_boundary_kind(const BesselFrontend *fe);
const char *bessel_boundary_field(const BesselFrontend *fe);
double bessel_boundary_value(const BesselFrontend *fe);
double bessel_boundary_width(const BesselFrontend *fe);
double bessel_boundary_strength(const BesselFrontend *fe);

/* Time evolution (SI values from semantic analysis). */
int bessel_has_time(const BesselFrontend *fe);
double bessel_time_t0(const BesselFrontend *fe);
double bessel_time_t1(const BesselFrontend *fe);
double bessel_time_dt(const BesselFrontend *fe);
long bessel_time_nsteps(const BesselFrontend *fe);

/* Classified terms of the governing equation (spec 6.4):
 *   kind 0 = kinetic   : value = c of c * laplacian(psi)
 *   kind 1 = potential : coeff = real coefficient expression of psi (signed)
 *   kind 2 = nonlinear : value = g of g * abs(psi)^2 * psi */
enum { BESSEL_TERM_KINETIC = 0, BESSEL_TERM_POTENTIAL = 1, BESSEL_TERM_NONLINEAR = 2 };
size_t bessel_num_eq_terms(const BesselFrontend *fe);
int bessel_eq_term_kind(const BesselFrontend *fe, size_t i);   /* -1 if out of range */
double bessel_eq_term_value(const BesselFrontend *fe, size_t i);
const void *bessel_eq_term_coeff(const BesselFrontend *fe, size_t i);

/* --- Function --- */
const char *bessel_function_name(const void *fn);
int bessel_function_return_kind(const void *fn);
size_t bessel_function_num_params(const void *fn);
const char *bessel_function_param_name(const void *fn, size_t i);
int bessel_function_param_kind(const void *fn, size_t i);
/* array parameters: number of dimensions (0 = scalar) and extent of dim k */
int bessel_function_param_rank(const void *fn, size_t i);
int64_t bessel_function_param_dim(const void *fn, size_t i, size_t k);
const void *bessel_function_body(const void *fn);

/* --- Block / statements --- */
size_t bessel_block_num_stmts(const void *block);
const void *bessel_block_stmt_at(const void *block, size_t i);
int bessel_stmt_kind(const void *stmt);

int bessel_return_has_expr(const void *stmt);
const void *bessel_return_expr(const void *stmt);

const void *bessel_if_cond(const void *stmt);
const void *bessel_if_then(const void *stmt);
int bessel_if_has_else(const void *stmt);
const void *bessel_if_else(const void *stmt);

/* for (init; cond; update) body -- init / cond / update are NULL if absent */
const void *bessel_for_init(const void *stmt);
const void *bessel_for_cond(const void *stmt);
const void *bessel_for_update(const void *stmt);
const void *bessel_for_body(const void *stmt);
/* Counted loop `for (int k = a; k < b | k <= b; k = k + c | k += c)`, c an
 * integer literal > 0, k not assigned in the body, b not changed by it. */
int bessel_for_counted(const void *stmt, const char **ivar, const void **lower,
                       const void **upper, int *inclusive, int64_t *step);

const void *bessel_while_cond(const void *stmt);
const void *bessel_while_body(const void *stmt);

/* Assignment, and also a local declaration with an initializer (`real x = 1;`).
 * bessel_assign_rhs returns NULL for a declaration without an initializer. */
const char *bessel_assign_name(const void *stmt);
const void *bessel_assign_rhs(const void *stmt);
/* Assignment: the lvalue expression (variable or a[i][j]) and "=", "+=", ... */
const void *bessel_assign_lvalue(const void *stmt);
const char *bessel_assign_op(const void *stmt);
/* Declaration: scalar kind, number of array dimensions, extent of dim k */
int bessel_decl_kind(const void *decl);
int bessel_decl_rank(const void *decl);
int64_t bessel_decl_dim(const void *decl, size_t k);

/* --- Expressions --- */
int bessel_expr_kind(const void *expr);
int64_t bessel_expr_int(const void *expr);
double bessel_expr_float(const void *expr);
double bessel_expr_complex_re(const void *expr);
double bessel_expr_complex_im(const void *expr);
const char *bessel_expr_var(const void *expr);
const char *bessel_expr_call_name(const void *expr);
size_t bessel_expr_call_num_args(const void *expr);
const void *bessel_expr_call_arg(const void *expr, size_t i);
int bessel_expr_binop(const void *expr);
const void *bessel_expr_lhs(const void *expr);
const void *bessel_expr_rhs(const void *expr);
int bessel_expr_unop(const void *expr);       /* 0 neg, 1 plus, 2 not, 3 unsupported */
const void *bessel_expr_operand(const void *expr);
int bessel_expr_bool(const void *expr);
/* a[i]: base (a variable or another index) and the index expression */
const void *bessel_expr_index_base(const void *expr);
const void *bessel_expr_index_idx(const void *expr);
/* { item, item, ... } (items are expressions or nested lists) */
size_t bessel_initlist_num(const void *expr);
const void *bessel_initlist_item(const void *expr, size_t i);
/* `expr [unit]`: inner expression and the SI scale factor of the unit. */
const void *bessel_expr_annot_inner(const void *expr);
double bessel_expr_annot_scale(const void *expr);
/* Predefined physical constant by name (e.g. pi); returns 1 and sets *value if known. */
int bessel_const_lookup(const char *name, double *value);
/* Compile-time value of an expression (spec 6.2), re + i*im; 1 if constant. */
int bessel_const_eval(const void *expr, double *re, double *im);

/* --- Physics declarations (domain / initial / operator / observable / equation / evolve) --- */
const char *bessel_phys_name(const void *decl);
const void *bessel_phys_expr(const void *decl);   /* initial: rhs; operator/observable: defining expr */
int bessel_phys_is_list(const void *decl);
size_t bessel_phys_num_list_items(const void *decl);
const void *bessel_phys_list_item(const void *decl, size_t i);
int64_t bessel_phys_rank(const void *decl);       /* number of parameters of an `initial` */
const char *bessel_phys_coord_name(const void *decl, size_t axis);
const char *bessel_phys_equation(const void *decl); /* equation class stored on the node */
const void *bessel_eq_lhs(const void *decl);
const void *bessel_eq_rhs(const void *decl);

#ifdef __cplusplus
}
#endif

#endif