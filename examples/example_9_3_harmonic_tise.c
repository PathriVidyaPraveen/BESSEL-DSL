#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../runtime/bessel_runtime.h"

static double pythag(double a, double b);


static void tql2(int n, double *d, double *e, double *z) {
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    for (int l = 0; l < n; l++) {
        int iter = 0;
        int m;
        do {
            for (m = l; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd) break;
            }
            if (m != l) {
                if (iter++ == 60) break;
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = pythag(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + (g >= 0 ? fabs(r) : -fabs(r)));
                double s = 1.0;
                double c = 1.0;
                double p = 0.0;
                int i;
                for (i = m - 1; i >= l; i--) {
                    double f = s * e[i];
                    double b = c * e[i];
                    r = pythag(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        d[i + 1] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f/r;
                    c = g/r;
                    g =d[i + 1] - p;
                    r =(d[i] - g)*s + 2.0*c*b;
                    p = s*r;
                    d[i + 1]  = g+p;
                    g = c*r-b;
                    for(int k = 0; k < n; k++) {
                        f = z[k*n + i+1];
                        z[k*n + i+1] = s* z[k*n + i] + c*f;
                        z[k*n +i] = c* z[k*n+i] - s*f;
                    }
                }
                if(r==0.0 && i>=l) continue;
                d[l] -=p;
                e[l] =g;
                e[m] =0.0;
            }
        } while (m !=l);
    }
}

static double pythag(double a, double b) {
    double absa = fabs(a);
    double absb = fabs(b);
    if (absa > absb) return absa * sqrt(1.0 + (absb/absa) * (absb/absa));
    else return (absb== 0.0 ? 0.0 : absb * sqrt(1.0 + (absa/absb) * (absa/absb)));
}

int main(void) {
    double a_min = -10.0;
    double a_max = 10.0;
    double dx = 0.05;

    long M = (long)round((a_max - a_min)/dx);
    long N = M + 1; 
    long K = M - 1;

    double hbar = 1.0;
    double mass = 1.0;
    double omega = 1.0;

    
    double c_kin = (hbar*hbar) / (2.0*mass *dx*dx); 
    double *D = (double *)malloc(K * sizeof(double));
    double *E_sub = (double *)malloc(K * sizeof(double));
    for (long j = 0; j < K; j++) {
        double x = a_min + (j + 1)*dx;
        double V = 0.5 * mass*omega*omega * x * x;
        D[j] = 2.0*c_kin + V;
        E_sub[j] = -c_kin;
    }

    
    int m_lanczos = 60;
    double **V_mat = (double **)malloc((m_lanczos + 1) * sizeof(double *));
    for (int i = 0; i <= m_lanczos; i++) {

        V_mat[i] = (double *)calloc(K, sizeof(double));
    }

    
    double norm_v1 = 0.0;
    for (long j = 0; j < K; j++) {

        double x = a_min + (j + 1) * dx;
        V_mat[0][j] = exp(-x * x / 2.0);
        norm_v1 += V_mat[0][j] * V_mat[0][j];
    }

    norm_v1 = sqrt(norm_v1);
    for (long j = 0; j < K; j++) V_mat[0][j] /= norm_v1;

    double *alpha = (double *)malloc(m_lanczos * sizeof(double));
    double *beta = (double *)calloc(m_lanczos + 1, sizeof(double));
    double *w = (double *)malloc(K * sizeof(double));

    int m = m_lanczos; /* Lanczos steps actually taken (fewer on an early breakdown) */
    for (int k = 0; k < m_lanczos; k++) {
       
        for (long j = 0; j < K; j++) {
            w[j] = D[j] * V_mat[k][j];
            if (j > 0) w[j] += E_sub[j - 1] * V_mat[k][j - 1];
            if (j < K - 1) w[j] += E_sub[j] * V_mat[k][j + 1];
        }

        if (k > 0) {
            for (long j = 0; j < K; j++) {
                w[j] -= beta[k - 1] * V_mat[k - 1][j];
            }
        }
        alpha[k] = 0.0;
        for (long j = 0; j < K; j++) alpha[k] += V_mat[k][j] * w[j];
        for (long j = 0; j < K; j++) w[j] -= alpha[k] * V_mat[k][j];

        for (int i = 0; i <= k; i++) {
            double dot = 0.0;
            for (long j = 0; j < K; j++) dot += V_mat[i][j] * w[j];
            for (long j = 0; j < K; j++) w[j] -= dot * V_mat[i][j];
        }

        double b_val = 0.0;
        for (long j = 0; j < K; j++) b_val += w[j] * w[j];
        b_val = sqrt(b_val);
        beta[k] = b_val;
        if (b_val < 1e-12 || k == m_lanczos - 1) { m = k + 1; break; }
        for (long j = 0; j < K; j++) V_mat[k + 1][j] = w[j] / b_val;
    }

   
    double *d_diag = (double *)malloc(m_lanczos * sizeof(double));
    double *e_sub = (double *)malloc(m_lanczos * sizeof(double));
    double *z_evec = (double *)calloc(m_lanczos * m_lanczos, sizeof(double));

    for (int i = 0; i < m; i++) {
        d_diag[i] = alpha[i];
        e_sub[i] = (i == 0) ? 0.0 : beta[i - 1];  
        z_evec[i * m + i] = 1.0;
    }

    tql2(m, d_diag, e_sub, z_evec);

    
    int min_idx = 0;
    double min_energy = d_diag[0];

    for (int i = 1; i < m; i++) {
        if (d_diag[i] < min_energy) {
            min_energy = d_diag[i];
            min_idx = i;
        }
    }

   
    double *psi = (double *)calloc(N, sizeof(double));
    for (long j = 0; j<K; j++) {
        for (int i = 0; i < m; i++) {
            psi[j + 1] += z_evec[i*m+min_idx] * V_mat[i][j];
        }
    }

   
    double norm_sq = 0.0;
    for (long j = 0; j <N; j++) norm_sq += psi[j] * psi[j] * dx;
    double norm_factor = 1.0 / sqrt(norm_sq);
    for (long j = 0; j < N; j++) psi[j] *= norm_factor;

    
    double exp_energy = 0.0;
    for (long j=1; j <=K; j++) {
        long idx = j- 1;
        double H_psi_j = D[idx]*psi[j];
        if (j>1) H_psi_j +=E_sub[idx - 1]*psi[j - 1];
        if (j<K) H_psi_j +=E_sub[idx]*psi[j + 1];
        exp_energy +=psi[j]*H_psi_j*dx;
    }

    bessel_print_scalar("energy",exp_energy);

    for (int i = 0; i<=m_lanczos; i++) free(V_mat[i]);
    free(V_mat);
    
    free(D); free(E_sub); free(alpha); free(beta); free(w);
    free(d_diag); free(e_sub); free(z_evec); free(psi);
    return 0;
}
