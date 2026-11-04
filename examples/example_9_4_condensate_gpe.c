#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
#include "../runtime/bessel_runtime.h"

#define N      1001
#define DX     0.1
#define XMIN   (-50.0)
#define HBAR   1.0
#define MASS   1.0
#define DT     0.005
#define TFROM  0.0
#define TTO    40.0
#define G_INT  1.5         

#define ABSORB_WIDTH    10.0
#define ABSORB_STRENGTH 0.05

#define PICARD_MAXITER  50
#define PICARD_TOL      1e-10


static double trap(double x) { return 0.5 * MASS * x * x; }


static double damping(int j) {
    double x = XMIN + j * DX;
    double xl = XMIN + ABSORB_WIDTH;   
    double xr = -xl;                  
    if (x < xl) {
        double depth = xl - x;        
        return ABSORB_STRENGTH * (depth / ABSORB_WIDTH) * (depth / ABSORB_WIDTH);

    }
    if (x > xr) {

        double depth = x - xr;
        return ABSORB_STRENGTH * (depth / ABSORB_WIDTH) * (depth / ABSORB_WIDTH);
    }
    return 0.0;
}

static void thomas(int n, const double complex *a, const double complex *b, const double complex *c, const double complex *d, double complex *x_out) {

    double complex *cp = (double complex *)malloc(n * sizeof(double complex));
    double complex *dp = (double complex *)malloc(n * sizeof(double complex));

    cp[0] = c[0]/b[0];
    dp[0] = d[0]/b[0];

    for (int j = 1; j < n; j++) {
        double complex denom = b[j] - a[j] * cp[j - 1];
        cp[j] = c[j] / denom;
        dp[j] = (d[j] - a[j] * dp[j - 1]) / denom;
    }
    x_out[n - 1] = dp[n - 1];
    
    for (int j = n - 2; j >= 0; j--) {
        x_out[j] = dp[j] - cp[j] * x_out[j + 1];
    }
    free(cp);
    free(dp);
}


static double total_probability(const double complex *psi) {
    double sum = 0.0;
    for (int j = 0; j < N; j++)
        sum += (creal(psi[j]) * creal(psi[j]) + cimag(psi[j]) * cimag(psi[j])) * DX;
    return sum;
}

int main(void) {

    double complex r = I * (HBAR * DT) / (4.0 * MASS * DX * DX);

    double complex *psi   = (double complex *)calloc(N, sizeof(double complex));
    double complex *u     = (double complex *)calloc(N, sizeof(double complex));
    double complex *rhs   = (double complex *)calloc(N, sizeof(double complex));
    double complex *a_vec = (double complex *)calloc(N, sizeof(double complex));
    double complex *b_vec = (double complex *)calloc(N, sizeof(double complex));
    double complex *c_vec = (double complex *)calloc(N, sizeof(double complex));
    double complex *d_vec = (double complex *)calloc(N, sizeof(double complex));
    double *density = (double *)malloc(N * sizeof(double));

   
    for (int j = 0; j < N; j++) {
        double x = XMIN + j * DX;
        psi[j] = exp(-x * x / (2.0 * 9.0)) + 0.0 * I;
    }

    int nsteps = (int)round((TTO - TFROM) / DT);
    int steps_not_converged = 0;  
    int max_picard_iters = 0;
    bessel_print_scalar("total_probability", total_probability(psi));  

    for (int step = 0; step < nsteps; step++) {
    
        for (int j = 0; j < N; j++) u[j] = psi[j];

        int converged = 0, iters_used = 0;
        for (int iter = 0; iter < PICARD_MAXITER; iter++) {
            iters_used = iter + 1;
           
            for (int j = 1; j < N - 1; j++) {
                double x = XMIN + j * DX;
                double mag2_u   = creal(u[j])   * creal(u[j])   + cimag(u[j])   * cimag(u[j]);
                double mag2_psi = creal(psi[j]) * creal(psi[j]) + cimag(psi[j]) * cimag(psi[j]);
                double rho_j    = 0.5 * (mag2_u + mag2_psi);
                double V_eff    = trap(x) + G_INT * rho_j;
                double W_j      = damping(j);

              
                double complex diag_rhs = (1.0 - 2.0 * r)
                    - I * (DT / (2.0 * HBAR)) * (V_eff - I * W_j);
                rhs[j] = diag_rhs * psi[j] + r * (psi[j - 1] + psi[j + 1]);
            }
            rhs[0]     = 0.0;
            rhs[N - 1] = 0.0;

          
            for (int j = 1; j < N - 1; j++) {
                double x = XMIN + j * DX;
                double mag2_u = creal(u[j]) * creal(u[j]) + cimag(u[j]) * cimag(u[j]);
                double mag2_p = creal(psi[j]) * creal(psi[j]) + cimag(psi[j]) * cimag(psi[j]);
                double rho_j  = 0.5 * (mag2_u + mag2_p);
                double V_eff  = trap(x) + G_INT * rho_j;
                double W_j    = damping(j);
                a_vec[j] = -r;
                b_vec[j] = (1.0 + 2.0 * r)
                    + I * (DT / (2.0 * HBAR)) * (V_eff - I * W_j);
                c_vec[j] = -r;
                d_vec[j] = rhs[j];
            }
           
            a_vec[0] = 0.0; b_vec[0] = 1.0; c_vec[0] = 0.0; d_vec[0] = 0.0;
            a_vec[N-1] = 0.0; b_vec[N-1] = 1.0; c_vec[N-1] = 0.0; d_vec[N-1] = 0.0;

            double complex *u_new = (double complex *)malloc(N * sizeof(double complex));
            thomas(N, a_vec, b_vec, c_vec, d_vec, u_new);

          
            double max_diff = 0.0;
            for (int j = 0; j < N; j++) {
                double diff = cabs(u_new[j] - u[j]);
                if (diff > max_diff) max_diff = diff;
                u[j] = u_new[j];
            }
            free(u_new);

            if (max_diff < PICARD_TOL) { converged = 1; break; }
        }
        if (!converged) steps_not_converged++;
        if (iters_used > max_picard_iters) max_picard_iters = iters_used;

        
        for (int j = 0; j < N; j++) psi[j] = u[j];
    }

    bessel_print_scalar("total_probability", total_probability(psi));  
    fprintf(stderr, "steps not converged = %d (max Picard iterations used = %d of %d)\n",
            steps_not_converged, max_picard_iters, PICARD_MAXITER);

   
    for (int j = 0; j < N; j++) {
        density[j] = creal(psi[j]) * creal(psi[j]) + cimag(psi[j]) * cimag(psi[j]);
    }
    long dims[1] = { N };
    bessel_write_field_csv("probability_density", density, dims, 1);

    free(psi); free(u); free(rhs);
    free(a_vec); free(b_vec); free(c_vec); free(d_vec); free(density);
    return 0;
}
