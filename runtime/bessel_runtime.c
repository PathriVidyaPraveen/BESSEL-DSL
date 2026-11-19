#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <time.h>
#include "bessel_runtime.h"

double bessel_wall_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* A part of a complex value that is pure rounding noise compared with the
 * other part (|part| <= 1e-12 * |other|) is not printed: the expectation value
 * of a Hermitian operator, for example, is real up to rounding. */
#define BESSEL_CPLX_NOISE 1e-12

static void format_complex(char *buf, size_t size, double real, double imag) {
    if (fabs(imag) <= BESSEL_CPLX_NOISE * fabs(real)) imag = 0.0;
    if (fabs(real) <= BESSEL_CPLX_NOISE * fabs(imag)) real = 0.0;
    if (imag == 0.0)
        snprintf(buf, size, "%.15g", real);
    else if (real == 0.0)
        snprintf(buf, size, "%.15gi", imag);
    else if (imag < 0)
        snprintf(buf, size, "%.15g - %.15gi", real, -imag);
    else
        snprintf(buf, size, "%.15g + %.15gi", real, imag);
}

/* Reported once per run (with the first step), and counted for a summary at exit. */
static long picard_failures = 0;

static void picard_summary(void) {
    fprintf(stderr, "bessel: warning: Picard iteration did not reach its tolerance in %ld time step(s)\n",
            picard_failures);
}

void bessel_picard_not_converged(int64_t step, double residual2) {
    if (picard_failures++ == 0) {
        fprintf(stderr, "bessel: warning: Picard iteration did not converge in time step %lld "
                        "(max |u(k+1) - u(k)| = %.3g); continuing with the last iterate\n",
                (long long)step, sqrt(residual2));
        atexit(picard_summary);
    }
}

void bessel_print_scalar(const char *name, double val) {
    printf("%s = %.15g\n", name, val);
}

void bessel_print_scalar_complex(const char *name, double real, double imag) {
    char buf[96];
    format_complex(buf, sizeof buf, real, imag);
    printf("%s = %s\n", name, buf);
}

/* Writes <name>.csv with one entry per grid point, in row-major order with the
 * first declared axis varying fastest (spec 3.4.7): a 1D field has one entry
 * per line, a 2D field one line per y with the x entries comma-separated, a 3D
 * field one line per (z, y). An entry is `ncomp` components of `width` doubles
 * (width 2: re, im of a complex value), joined with ';'. */
static int write_entries(const char *name, const double *data, const long *dims, int n_axes,
                         long ncomp, int width) {
    char filename[300];
    snprintf(filename, sizeof(filename), "%s.csv", name);
    FILE *fp = fopen(filename, "w");
    if (!fp) {
        fprintf(stderr, "Error: could not open %s for writing\n", filename);
        return -1;
    }
    long nx = n_axes >= 1 ? dims[0] : 1;
    long total = 1;
    for (int i = 0; i < n_axes; i++) total *= dims[i];
    long stride = ncomp * width;
    for (long p = 0; p < total; p++) {
        const double *v = data + p * stride;
        for (long c = 0; c < ncomp; c++) {
            if (c) fputc(';', fp);
            if (width == 2) {
                char buf[96];
                format_complex(buf, sizeof buf, v[2 * c], v[2 * c + 1]);
                fputs(buf, fp);
            } else {
                fprintf(fp, "%.15g", v[c]);
            }
        }
        int line_end = (n_axes == 1 || n_axes > 3) ? 1 : ((p + 1) % nx == 0);
        fputs(line_end ? "\n" : ",", fp);
    }
    fclose(fp);
    return 0;
}

int bessel_write_field_csv(const char *name, const double *data, const long *dims, int n_axes) {
    return write_entries(name, data, dims, n_axes, 1, 1);
}

int bessel_write_field_csv_ext(const char *name, const double *data, const long *dims,
                               int n_axes, long ncomp, int is_complex) {
    return write_entries(name, data, dims, n_axes, ncomp, is_complex ? 2 : 1);
}
