#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
#include "../runtime/bessel_runtime.h"

static double barrier(double x) {
    if (x > 49.0 && x < 51.0) return 5.0;
    return 0.0;
}

typedef struct {
    long N;
    double complex a;
    double complex b;
    double complex c;
    double complex *bp;
    double complex *cp;
    double complex *z;
    double complex v_last;
    double complex one_plus_vTz;
} CyclicSolver;

static CyclicSolver *init_cyclic_solver(long N, double complex a, double complex b, double complex c) {
    CyclicSolver *s = (CyclicSolver *)malloc(sizeof(CyclicSolver));
    s->N = N;
    s->a = a;
    s->b = b;
    s->c = c;

    s->bp = (double complex *)malloc(N * sizeof(double complex));
    s->cp = (double complex *)malloc(N * sizeof(double complex));
    s->z = (double complex *)malloc(N * sizeof(double complex));

    double complex gamma = -b;

    for (long j = 0; j < N; j++) s->bp[j] = b;
    s->bp[0] = b - gamma;
    s->bp[N - 1] = b - (a * c) / gamma;

    s->cp[0] = c / s->bp[0];

    for (long j = 1; j < N; j++) {
        s->cp[j] = c / (s->bp[j] - a * s->cp[j - 1]);
    }

    double complex *u = (double complex *)calloc(N, sizeof(double complex));
    u[0] = gamma;
    u[N - 1] = a;

    double complex *d_temp = (double complex *)malloc(N * sizeof(double complex));
    d_temp[0] = u[0] / s->bp[0];
    for (long j = 1; j < N; j++) {
        d_temp[j] = (u[j] - a * d_temp[j - 1]) / (s->bp[j] - a * s->cp[j - 1]);
    }
    s->z[N - 1] = d_temp[N - 1];

    for (long j = N - 2; j >= 0; j--) {
        s->z[j] = d_temp[j] - s->cp[j] * s->z[j + 1];
    }

    free(d_temp);
    free(u);

    s->v_last = c / gamma;
    s->one_plus_vTz = 1.0 + (s->z[0] + s->v_last * s->z[N - 1]);
    return s;
}

static void free_cyclic_solver(CyclicSolver *s) {
    if (!s) return;
    free(s->bp);
    free(s->cp);
    free(s->z);
    free(s);
}

static void solve_cyclic(CyclicSolver *s, const double complex *rhs, double complex *out, double complex *work_dp, double complex *work_y) {
    long N = s->N;
    double complex a = s->a;
    work_dp[0] = rhs[0] / s->bp[0];
    for (long j = 1; j < N; j++) {
        work_dp[j] = (rhs[j] - a * work_dp[j - 1]) / (s->bp[j] - a * s->cp[j - 1]);
    }
    work_y[N - 1] = work_dp[N - 1];
    for (long j = N - 2; j >= 0; j--) {
        work_y[j] = work_dp[j] - s->cp[j] * work_y[j + 1];
    }
    double complex vTy = work_y[0] + s->v_last * work_y[N - 1];
    double complex factor = vTy / s->one_plus_vTz;
    for (long j = 0; j < N; j++) {
        out[j] = work_y[j] - factor * s->z[j];
    }
}

int main(int argc, char **argv) {
    long Nx = 1000;
    long Ny = 1000;
    double dx = 0.1;
    double dy = 0.1;
    double hbar = 1.0;
    double mass = 1.0;
    double dt = 0.01;
    double k0 = 3.0;
    int nsteps = 2000;

    if (argc > 1) {
        nsteps = atoi(argv[1]);
    }

    long total_points = Nx * Ny;
    double complex *psi = (double complex *)malloc(total_points * sizeof(double complex));
    double *density = (double *)malloc(total_points * sizeof(double));

    
    for (long y_idx = 0; y_idx < Ny; y_idx++) {
        double y = y_idx * dy;
        double gy = exp(-pow(y - 50.0, 2) / (2.0 * 25.0));

        for (long x_idx = 0; x_idx < Nx; x_idx++) {
            double x = x_idx * dx;
            double gx = exp(-pow(x - 20.0, 2) / (2.0 * 25.0));
            double complex phase = cexp(I * k0 * x);
            psi[y_idx * Nx + x_idx] = gx * gy * phase;

        }
    }

    double complex rx = I * (hbar * dt) / (4.0 * mass * dx * dx);
    double complex ry = I * (hbar * dt) / (4.0 * mass * dy * dy);

    
    CyclicSolver **solvers_y = (CyclicSolver **)malloc(Nx * sizeof(CyclicSolver *));
    for (long x_idx = 0; x_idx < Nx; x_idx++) {
        double x = x_idx * dx;
        double complex b_y = 1.0 + 2.0 * ry + I * (dt / (4.0 * hbar)) * barrier(x);
        solvers_y[x_idx] = init_cyclic_solver(Ny, -ry, b_y, -ry);

    }

    
    double complex *ax = (double complex *)malloc(Nx * sizeof(double complex));
    double complex *bx = (double complex *)malloc(Nx * sizeof(double complex));
    double complex *cx = (double complex *)malloc(Nx * sizeof(double complex));
    for (long x_idx = 0; x_idx < Nx; x_idx++) {
        double x = x_idx * dx;
        ax[x_idx] = -rx;
        cx[x_idx] = -rx;
        bx[x_idx] = 1.0 + 2.0 * rx + I * (dt / (4.0 * hbar)) * barrier(x);

    }
    
    double complex gamma_x = -bx[0];
    double complex *bpx = (double complex *)malloc(Nx * sizeof(double complex));
    for (long j = 0; j < Nx; j++) bpx[j] = bx[j];
    bpx[0] = bx[0] - gamma_x;
    bpx[Nx - 1] = bx[Nx - 1] - (ax[0] * cx[Nx - 1]) / gamma_x;

    double complex *cpx = (double complex *)malloc(Nx * sizeof(double complex));
    cpx[0] = cx[0] / bpx[0];
    for (long j = 1; j < Nx; j++) {
        cpx[j] = cx[j] / (bpx[j] - ax[j] * cpx[j - 1]);
    }

    double complex *zx = (double complex *)malloc(Nx * sizeof(double complex));
    double complex *ux = (double complex *)calloc(Nx, sizeof(double complex));
    ux[0] = gamma_x;
    ux[Nx - 1] = ax[Nx - 1];

    double complex *dtmp = (double complex *)malloc(Nx * sizeof(double complex));
    dtmp[0] = ux[0] / bpx[0];

    for (long j = 1; j < Nx; j++) {
        dtmp[j] = (ux[j] - ax[j] * dtmp[j - 1]) / (bpx[j] - ax[j] * cpx[j - 1]);
    }
    zx[Nx - 1] = dtmp[Nx - 1];
    for (long j = Nx - 2; j >= 0; j--) {
        zx[j] = dtmp[j] - cpx[j] * zx[j + 1];
    }

    free(dtmp);
    free(ux);
    double complex vx_last = cx[0] / gamma_x;
    double complex one_plus_vxTzx = 1.0 + (zx[0] + vx_last * zx[Nx - 1]);

    
    double complex *line_in = (double complex *)malloc(Ny * sizeof(double complex));
    double complex *line_rhs = (double complex *)malloc(Ny * sizeof(double complex));
    double complex *line_out = (double complex *)malloc(Ny * sizeof(double complex));
    double complex *work_dp = (double complex *)malloc(Ny * sizeof(double complex));
    double complex *work_y = (double complex *)malloc(Ny * sizeof(double complex));

    
    for (int step = 0; step < nsteps; step++) {
        int sweep_x_first = (step % 2 == 0);

        if (sweep_x_first) {
           
            for (long y_idx = 0; y_idx < Ny; y_idx++) {
                double complex *row = &psi[y_idx * Nx];
                for (long x = 0; x < Nx; x++) {

                    long prev = (x == 0) ? Nx - 1 : x - 1;
                    long next = (x == Nx - 1) ? 0 : x + 1;
                    double V_val = barrier(x * dx);
                    double complex diag_rhs = 1.0 - 2.0 * rx - I * (dt / (4.0 * hbar)) * V_val;
                    line_rhs[x] = diag_rhs * row[x] + rx * (row[prev] + row[next]);
                }
               
                work_dp[0] = line_rhs[0] / bpx[0];
                for (long j = 1; j < Nx; j++) {
                    work_dp[j] = (line_rhs[j] - ax[j] * work_dp[j - 1]) / (bpx[j] - ax[j] * cpx[j - 1]);
                }
                work_y[Nx - 1] = work_dp[Nx - 1];
                for (long j = Nx - 2; j >= 0; j--) {
                    work_y[j] = work_dp[j] - cpx[j] * work_y[j + 1];
                }
                double complex factor = (work_y[0] + vx_last * work_y[Nx - 1]) / one_plus_vxTzx;
                for (long x = 0; x < Nx; x++) {
                    row[x] = work_y[x] - factor * zx[x];
                }
            }

            
            for (long x_idx = 0; x_idx < Nx; x_idx++) {
                for (long y = 0; y < Ny; y++) line_in[y] = psi[y * Nx + x_idx];
                double V_val = barrier(x_idx * dx);
                double complex diag_rhs = 1.0 - 2.0 * ry - I * (dt / (4.0 * hbar)) * V_val;
                for (long y = 0; y < Ny; y++) {
                    long prev = (y == 0) ? Ny - 1 : y - 1;
                    long next = (y == Ny - 1) ? 0 : y + 1;
                    line_rhs[y] = diag_rhs * line_in[y] + ry * (line_in[prev] + line_in[next]);
                }
                solve_cyclic(solvers_y[x_idx], line_rhs, line_out, work_dp, work_y);
                for (long y = 0; y < Ny; y++) psi[y * Nx + x_idx] = line_out[y];
            }
        } 

        else {
           
            for (long x_idx = 0; x_idx < Nx; x_idx++) {
                for (long y = 0; y < Ny; y++) line_in[y] = psi[y * Nx + x_idx];
                double V_val = barrier(x_idx * dx);
                double complex diag_rhs = 1.0 - 2.0 * ry - I * (dt / (4.0 * hbar)) * V_val;
                for (long y = 0; y < Ny; y++) {
                    long prev = (y == 0) ? Ny - 1 : y - 1;
                    long next = (y == Ny - 1) ? 0 : y + 1;
                    line_rhs[y] = diag_rhs * line_in[y] + ry * (line_in[prev] + line_in[next]);
                }
                solve_cyclic(solvers_y[x_idx], line_rhs, line_out, work_dp, work_y);
                for (long y = 0; y < Ny; y++) psi[y * Nx + x_idx] = line_out[y];
            }

            for (long y_idx = 0; y_idx < Ny; y_idx++) {
                double complex *row = &psi[y_idx * Nx];
                for (long x = 0; x < Nx; x++) {
                    long prev = (x == 0) ? Nx - 1 : x - 1;
                    long next = (x == Nx - 1) ? 0 : x + 1;
                    double V_val = barrier(x * dx);
                    double complex diag_rhs = 1.0 - 2.0 * rx - I * (dt / (4.0 * hbar)) * V_val;
                    line_rhs[x] = diag_rhs * row[x] + rx * (row[prev] + row[next]);
                }
                work_dp[0] = line_rhs[0] / bpx[0];
                for (long j = 1; j < Nx; j++) {
                    work_dp[j] = (line_rhs[j] - ax[j] * work_dp[j - 1]) / (bpx[j] - ax[j] * cpx[j - 1]);
                }

                work_y[Nx - 1] = work_dp[Nx - 1];
                for (long j = Nx - 2; j >= 0; j--) {
                    work_y[j] = work_dp[j] - cpx[j] * work_y[j + 1];
                }
                double complex factor = (work_y[0] + vx_last * work_y[Nx - 1]) / one_plus_vxTzx;
                for (long x = 0; x < Nx; x++) {
                    row[x] = work_y[x] - factor * zx[x];
                }
            }
        }
    }

    
    for (long i = 0; i < total_points; i++) {
        density[i] = creal(psi[i]) * creal(psi[i]) + cimag(psi[i]) * cimag(psi[i]);
    }
    
    long dims[2] = { Nx, Ny };
    bessel_write_field_csv("probability_density", density, dims, 2);

    
    for (long x = 0; x < Nx; x++) free_cyclic_solver(solvers_y[x]);
    free(solvers_y);
    free(ax); free(bx); free(cx); free(bpx); free(cpx); free(zx);
    free(line_in); free(line_rhs); free(line_out); free(work_dp); free(work_y);
    free(psi); free(density);
    return 0;
}
