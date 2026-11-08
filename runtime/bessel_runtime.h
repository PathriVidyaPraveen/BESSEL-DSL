#ifndef BESSEL_RUNTIME_H
#define BESSEL_RUNTIME_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

void bessel_print_scalar(const char *name, double val);
void bessel_print_scalar_complex(const char *name, double real, double imag);
int bessel_write_field_csv(const char *name, const double *data, const long *dims, int n_axes);

/* Wall-clock time in seconds (monotonic clock), for timing generated code
 * against the reference programs (spec chapter 8). */
double bessel_wall_time(void);

#ifdef __cplusplus
}
#endif

#endif