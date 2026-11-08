/* Hand-written TISE baseline for the Chapter 8 benchmark (spec 8.2).
 * usage: tise_baseline [h]      (grid step, default 0.05)
 * prints: energy = <H>
 */
#include "bessel_runtime.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

double bessel_tise_lowest_mr(int64_t v_rank, void *v_desc, int64_t psi_rank,
                             void *psi_desc, int64_t steps_rank, void *steps_desc,
                             double kinetic, int64_t bnd_kind, int64_t psi_complex);

/* ranked memref descriptors, the layout bessel_tise_lowest_mr expects */
typedef struct { double *alloc, *data; int64_t off, size[2], stride[2]; } Desc2;
typedef struct { double *alloc, *data; int64_t off, size[1], stride[1]; } Desc1;

int main(int argc, char **argv) {
    double a = -10.0, b = 10.0;
    double h = argc > 1 ? atof(argv[1]) : 0.05;
    double hbar = 1.0, mass = 1.0, omega = 1.0;
    long N = (long)llround((b - a) / h) + 1; /* grid points, both ends included */

    double *V = malloc(N * sizeof(double));
    double *psi = malloc(N * sizeof(double));
    if (!V || !psi) return 1;
    for (long j = 0; j < N; j++) {
        double x = a + j * h;
        V[j] = 0.5 * mass * omega * omega * x * x;
    }

    /* memref<N x 1 x f64> for V and psi, memref<1 x f64> for the step */
    Desc2 dv = {V, V, 0, {N, 1}, {1, 1}};
    Desc2 dp = {psi, psi, 0, {N, 1}, {1, 1}};
    double steps[1] = {h};
    Desc1 ds = {steps, steps, 0, {1}, {1}};
    double kinetic = -(hbar * hbar) / (2.0 * mass);
    (void)bessel_tise_lowest_mr(2, &dv, 2, &dp, 1, &ds, kinetic, /*dirichlet*/ 2, 0);

    /* energy = sum psi_j (H psi)_j h, with psi = 0 at both ends */
    double c = -kinetic / (h * h), e = 0.0;
    for (long j = 1; j < N - 1; j++) {
        double hp = c * (2.0 * psi[j] - psi[j - 1] - psi[j + 1]) + V[j] * psi[j];
        e += psi[j] * hp * h;
    }
    bessel_print_scalar("energy", e);
    free(V);
    free(psi);
    return 0;
}