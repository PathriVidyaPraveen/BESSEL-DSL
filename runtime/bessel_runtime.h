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

#ifdef __cplusplus
}
#endif

#endif 
