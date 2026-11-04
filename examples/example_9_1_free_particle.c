#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
#include "../runtime/bessel_runtime.h"

int main(int argc, char **argv) {
    long N = 1000;
    double x_min = 0.0;
    double dx = 0.1;
    double hbar = 1.0;
    double mass = 1.0;
    double dt = 0.01;
    double t_from = 0.0;
    double t_to = 50.0;

    int nsteps = (int)round((t_to - t_from) / dt);
    if (argc > 1) {
        nsteps = atoi(argv[1]);
    }

    double complex *psi = (double complex *)malloc(N * sizeof(double complex));
    double complex *rhs = (double complex *)malloc(N * sizeof(double complex));
    double complex *y = (double complex *)malloc(N * sizeof(double complex));
    double complex *z = (double complex *)malloc(N * sizeof(double complex));
    double *density = (double *)malloc(N * sizeof(double));

   
    for (long j = 0; j < N; j++) {

        double x = x_min + j * dx;
        double g = exp(-pow(x - 50.0, 2) / (2.0 * 25.0));
        psi[j] = g + 0.0 * I;

    }

   
    double prob_init = 0.0;
    for (long j = 0; j < N; j++) {
        prob_init += (creal(psi[j]) * creal(psi[j]) + cimag(psi[j]) * cimag(psi[j])) * dx;
    }

    bessel_print_scalar("total_probability", prob_init);

   
    double complex r = I * (hbar * dt) / (4.0 * mass * dx * dx);
    double complex a = -r;
    double complex b = 1.0 + 2.0 * r;
    double complex c = -r;

    
    double complex gamma = -b;
    double complex *bp = (double complex *)malloc(N * sizeof(double complex));
    for (long j = 0; j < N; j++) bp[j] = b;
    bp[0] = b - gamma;
    bp[N - 1] = b - (a * c) / gamma;

  
    double complex *cp = (double complex *)malloc(N * sizeof(double complex));
    cp[0] = c / bp[0];
    for (long j = 1; j < N; j++) {
        cp[j] = c / (bp[j] - a * cp[j - 1]);
    }

   
    double complex *u = (double complex *)calloc(N, sizeof(double complex));
    u[0] = gamma;
    u[N - 1] = a;

   
    double complex *d_temp = (double complex *)malloc(N * sizeof(double complex));
    d_temp[0] = u[0] / bp[0];
    for (long j = 1; j < N; j++) {
        d_temp[j] = (u[j] - a * d_temp[j - 1]) / (bp[j] - a * cp[j - 1]);
    }
    z[N - 1] = d_temp[N - 1];
    for (long j = N - 2; j >= 0; j--) {
        z[j] = d_temp[j] - cp[j] * z[j + 1];
    }
    free(d_temp);
    free(u);

    
    double complex v_last = c / gamma;
    double complex one_plus_vTz = 1.0 + (z[0] + v_last * z[N - 1]);

   
    double complex *d_prime = (double complex *)malloc(N * sizeof(double complex));
    for (int step = 0; step < nsteps; step++) {
       
        for (long j = 0; j < N; j++) {
            long prev = (j == 0) ? N - 1 : j - 1;
            long next = (j == N - 1) ? 0 : j + 1;
            rhs[j] = (1.0 - 2.0 * r) * psi[j] + r * (psi[prev] + psi[next]);
        }

       
        d_prime[0] = rhs[0] / bp[0];
        for (long j = 1; j < N; j++) {
            d_prime[j] = (rhs[j] - a * d_prime[j - 1]) / (bp[j] - a * cp[j - 1]);
        }
        y[N - 1] = d_prime[N - 1];
        for (long j = N - 2; j >= 0; j--) {
            y[j] = d_prime[j] - cp[j] * y[j + 1];
        }

       
        double complex vTy = y[0] + v_last * y[N - 1];
        double complex factor = vTy / one_plus_vTz;
        for (long j = 0; j < N; j++) {
            psi[j] = y[j] - factor * z[j];
        }
    }
    free(d_prime);
    free(bp);
    free(cp);

    
    double prob_final = 0.0;
    
    for (long j = 0; j < N; j++) {
        double mag2 = creal(psi[j]) * creal(psi[j]) + cimag(psi[j]) * cimag(psi[j]);
        density[j] = mag2;
        prob_final += mag2 * dx;
    }
    bessel_print_scalar("total_probability", prob_final);

    long dims[1] = { N };
    bessel_write_field_csv("probability_density", density, dims, 1);

    free(psi);
    free(rhs);
    free(y);
    free(z);
    free(density);
    return 0;
}
