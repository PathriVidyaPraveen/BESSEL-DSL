#ifndef BESSEL_RUNTIME_H
#define BESSEL_RUNTIME_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

void bessel_print_scalar(const char *name, double val);
void bessel_print_scalar_complex(const char *name, double real, double imag);
int bessel_write_field_csv(const char *name, const double *data, const long *dims, int n_axes);
int bessel_write_field_csv_ext(const char *name, const double *data, const long *dims,
                               int n_axes, long ncomp, int is_complex);

/* Wall-clock time in seconds (monotonic clock), for timing generated code
 * against the reference programs (spec chapter 8). */
double bessel_wall_time(void);

/* Entry points called by the generated code (MLIR unranked-memref ABI). */
void bessel_print_scalar_mr(int64_t name_rank, void *name_desc, double v);
void bessel_print_scalar_complex_mr(int64_t name_rank, void *name_desc, double re, double im);
void bessel_write_field_mr(int64_t name_rank, void *name_desc, int64_t rank, void *desc);
void bessel_write_field_ext_mr(int64_t name_rank, void *name_desc, int64_t rank, void *desc,
                               int64_t ncomp, int64_t is_complex);
double bessel_tise_lowest_mr(int64_t v_rank, void *v_desc,
    int64_t psi_rank, void *psi_desc,
    int64_t steps_rank, void *steps_desc,
    double kinetic, int64_t bnd_kind,
    int64_t psi_complex);
/* GPE: Picard iteration stopped at its limit in time step `step` with
 * max |u(k+1) - u(k)|^2 = residual2 above the tolerance (spec 3.5.6). */
void bessel_picard_not_converged(int64_t step, double residual2);

#ifdef __cplusplus
}
#endif

#endif
