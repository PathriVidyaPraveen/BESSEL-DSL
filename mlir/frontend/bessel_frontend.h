#ifndef BESSEL_FRONTEND_H
#define BESSEL_FRONTEND_H

#include <stdio.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BesselFrontend BesselFrontend;

BesselFrontend *bessel_frontend_open(const char *path, int *status);
void bessel_frontend_print_stencil(const BesselFrontend *fe, FILE *out);
void bessel_frontend_close(BesselFrontend *fe);

/* ============================================================================
 * AST ACCESSORS FOR MLIRGEN
 * ========================================================================= */

/* --- Module --- */
size_t bessel_module_num_functions(const BesselFrontend *fe);
const void *bessel_module_function_at(const BesselFrontend *fe, size_t i);

/* --- Function --- */
const char *bessel_function_name(const void *fn);
int bessel_function_return_kind(const void *fn);
size_t bessel_function_num_params(const void *fn);
const char *bessel_function_param_name(const void *fn, size_t i);
int bessel_function_param_kind(const void *fn, size_t i);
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

const void *bessel_for_lower(const void *stmt);
const void *bessel_for_upper(const void *stmt);
const void *bessel_for_step(const void *stmt);
const char *bessel_for_ivar(const void *stmt);
const void *bessel_for_body(const void *stmt);

const void *bessel_while_cond(const void *stmt);
const void *bessel_while_body(const void *stmt);

const char *bessel_assign_name(const void *stmt);
const void *bessel_assign_rhs(const void *stmt);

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

/* --- Physics declarations --- */
int bessel_phys_kind(const void *decl);
const char *bessel_phys_name(const void *decl);
const void *bessel_phys_expr(const void *decl);
int bessel_phys_is_list(const void *decl);
size_t bessel_phys_num_list_items(const void *decl);
const void *bessel_phys_list_item(const void *decl, size_t i);
int bessel_phys_elem_kind(const void *decl);
int64_t bessel_phys_arity(const void *decl);
int64_t bessel_phys_rank(const void *decl);
int64_t *bessel_phys_shape(const void *decl);
const char *bessel_phys_coord_name(const void *decl, size_t axis);
const char *bessel_phys_equation(const void *decl);
double bessel_phys_from(const void *decl);
double bessel_phys_to(const void *decl);
double bessel_phys_step(const void *decl);
const void *bessel_phys_op_expr(const void *decl);
const char *bessel_phys_eigen_name(const void *decl);
const char *bessel_phys_eigenvalue_name(const void *decl);

#ifdef __cplusplus
}
#endif

#endif