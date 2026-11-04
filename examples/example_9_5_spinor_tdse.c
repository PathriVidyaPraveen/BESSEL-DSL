#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
#include "../runtime/bessel_runtime.h"

#define HBAR  1.054571817e-34
#define MASS  9.1093837139e-31
#define EV_J  1.602176634e-19  

#define N     1000
#define DX    1e-10            
#define XMIN  0.0
#define DT    1e-16            
#define TFROM 0.0
#define TTO   1e-12            
#define K0    5e8              

static double barrier_V(double x) {
    if (x > 60e-9 && x < 65e-9) return 0.02 * EV_J;
    return 0.0;
}


typedef struct {
    int n;
    double complex a, c;
    double complex gamma, v_last, denom;
    double complex *bp;  
    double complex *cpA;  
    double complex *z;   
} CyclicTS;

static CyclicTS *cts_create(int n, double complex a, const double complex *b, double complex c) {
    CyclicTS *s = malloc(sizeof(CyclicTS));

    s->n = n; s->a = a; s->c = c;
    s->bp  = malloc(n * sizeof(double complex));
    s->cpA = malloc(n * sizeof(double complex));
    s->z   = malloc(n * sizeof(double complex));

    double complex gam = -b[0];
    s->gamma  = gam;
    s->v_last = c / gam;

    for (int j = 0; j < n; j++) s->bp[j] = b[j];
    s->bp[0]= b[0] - gam;
    s->bp[n-1] = b[n-1]- a*c/gam;

    s->cpA[0] = c/s->bp[0];
    for (int j = 1; j < n; j++)
        s->cpA[j] = c / (s->bp[j] - a * s->cpA[j - 1]);

    
    double complex *dp = malloc(n * sizeof(double complex));
    dp[0] = gam/ s->bp[0];
    for (int j = 1; j < n; j++) {
        double complex uj = (j == n - 1) ? a : 0.0;
        dp[j] = (uj - a * dp[j - 1]) / (s->bp[j] - a * s->cpA[j - 1]);
    }
    s->z[n - 1] = dp[n-1];
    for (int j = n - 2; j >= 0; j--)
        s->z[j] = dp[j] - s->cpA[j] * s->z[j + 1];
    free(dp);
    s->denom = 1.0 + s->z[0] + s->v_last * s->z[n - 1];
    return s;
}

static void cts_solve(const CyclicTS *s, const double complex *rhs, double complex *out) {
    int n = s->n;
    double complex a = s->a;
    double complex *dp = malloc(n * sizeof(double complex));
    double complex *y  = malloc(n * sizeof(double complex));

    dp[0] = rhs[0] / s->bp[0];
    for (int j = 1; j < n; j++)
        dp[j] = (rhs[j] - a * dp[j - 1]) / (s->bp[j] - a * s->cpA[j - 1]);

    y[n - 1] = dp[n - 1];
    for (int j = n - 2; j >= 0; j--)
        y[j] = dp[j] - s->cpA[j] * y[j + 1];

    double complex vTy = y[0] + s->v_last * y[n - 1];
    double complex f   = vTy / s->denom;
    for (int j = 0; j < n; j++) out[j] = y[j] - f * s->z[j];

    free(dp); free(y);
}

static void cts_free(CyclicTS *s) {
    if (!s) return;
    free(s->bp); free(s->cpA); free(s->z); free(s);
}


static void print_observables(const double complex *chi_up, const double complex *chi_down,const double *V_grid) {
    double c_kin = -(HBAR * HBAR) / (2.0 * MASS);  
    double energy_re = 0.0;
    double spin_z    = 0.0;

    for (int j = 0; j < N; j++) {
        int prev = (j == 0) ? N - 1 : j - 1;
        int next = (j == N - 1) ? 0 : j + 1;

    
        double complex H_up = c_kin * (chi_up[prev] - 2.0 * chi_up[j] + chi_up[next]) / (DX * DX)+ V_grid[j] * chi_up[j];
        double complex H_down = c_kin * (chi_down[prev] - 2.0 * chi_down[j] + chi_down[next]) / (DX * DX) + V_grid[j] * chi_down[j];

        
        energy_re += creal(conj(chi_up[j])   * H_up + conj(chi_down[j]) * H_down) * DX;

        
        double m2u = creal(chi_up[j])   * creal(chi_up[j]) + cimag(chi_up[j])   * cimag(chi_up[j]);
        double m2d = creal(chi_down[j]) * creal(chi_down[j]) + cimag(chi_down[j]) * cimag(chi_down[j]);
        spin_z += (m2u - m2d) * DX;
    }

    bessel_print_scalar("energy", energy_re);
    bessel_print_scalar("spin_z", spin_z);
}

int main(void) {
  
    double complex r = I * (HBAR * DT) / (4.0 * MASS * DX * DX);
    double complex neg_r = -r; 

    double *V_grid = malloc(N * sizeof(double));
    for (int j = 0; j < N; j++)
        V_grid[j] = barrier_V(XMIN + j * DX);

   
    double complex *chi_up   = malloc(N * sizeof(double complex));
    double complex *chi_down = malloc(N * sizeof(double complex));
    double complex *rhs_up   = malloc(N * sizeof(double complex));
    double complex *rhs_down = malloc(N * sizeof(double complex));

    
    for (int j = 0; j < N; j++) {
        double x = XMIN + j * DX;
        double g = exp(-pow(x - 30e-9, 2) / (2.0 * 25e-18));
        chi_up[j]   = g * cexp(I * K0 * x);
        chi_down[j] = 0.0 + 0.0 * I;
    }

    
    double complex *b_lhs = malloc(N * sizeof(double complex));
    double complex *b_rhs = malloc(N * sizeof(double complex));
    for (int j = 0; j < N; j++) {
        double complex Vterm = I * (DT/(2.0 * HBAR)) * V_grid[j];
        b_lhs[j] = 1.0 + 2.0*r + Vterm;
        b_rhs[j] = 1.0 - 2.0*r - Vterm;  
    }

 
    CyclicTS *solver = cts_create(N, neg_r, b_lhs, neg_r);

    int nsteps =(int)round((TTO-TFROM)/DT);

    print_observables(chi_up, chi_down, V_grid);  

    for (int step = 0; step < nsteps; step++) {
    
        for (int j = 0; j < N; j++) {
            int prev = (j ==0) ? N-1 : j-1;
            int next = (j ==N-1) ? 0 : j+1;
          
            rhs_up[j]   = b_rhs[j] * chi_up[j] + r * (chi_up[prev]   + chi_up[next]);
            rhs_down[j] = b_rhs[j] * chi_down[j] + r * (chi_down[prev] + chi_down[next]);
        }
        cts_solve(solver, rhs_up,   chi_up);
        cts_solve(solver, rhs_down, chi_down);
    }

    print_observables(chi_up, chi_down, V_grid);  

    cts_free(solver);
    free(chi_up); free(chi_down);
    free(rhs_up); free(rhs_down);
    free(V_grid); free(b_lhs); free(b_rhs);
    return 0;
}
