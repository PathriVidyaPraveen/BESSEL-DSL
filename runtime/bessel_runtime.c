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

void bessel_print_scalar(const char *name, double val) {
    printf("%s = %.15g\n", name, val);
}

void bessel_print_scalar_complex(const char *name, double real, double imag) {
    if(imag == 0.0) {
        printf("%s = %.15g\n", name, real);
    } 
    else if(real == 0.0) {
        printf("%s = %.15gi\n", name, imag);
    }
    else if(imag < 0) {
        printf("%s = %.15g - %.15gi\n", name, real, -imag);
    }
    else {
        printf("%s = %.15g + %.15gi\n", name, real, imag);
    }
}

int bessel_write_field_csv(const char *name, const double *data, const long *dims, int n_axes) {
    char filename[256];
    snprintf(filename, sizeof(filename), "%s.csv", name);
    FILE *fp = fopen(filename, "w");
    if (!fp){

        fprintf(stderr, "Error: could not open %s for writing\n", filename);
        return -1;
    }

    if(n_axes == 1){
        long n = dims[0];
        for(long i = 0; i < n; i++) {
            fprintf(fp, "%.15g\n", data[i]);
        }
    }
     else if (n_axes == 2){
        long nx = dims[0];
        long ny = dims[1];
        for(long y = 0; y < ny; y++) {
         for(long x = 0; x < nx; x++) {
            fprintf(fp, "%.15g%s", data[y * nx + x], (x + 1 == nx) ? "\n" : ",");
            }

        }
    } 
    else if(n_axes == 3) {
        long nx = dims[0];
        long ny = dims[1];
        long nz = dims[2];
        for(long z = 0; z < nz; z++) {
            for(long y = 0; y < ny; y++) {
             for(long x = 0; x < nx; x++) {
                    long idx = (z * ny + y) * nx + x;
                    fprintf(fp, "%.15g%s", data[idx], (x + 1 == nx) ? "\n" : ",");
                }
            }
        }
    }

    else {
        long total = 1;
        for(int i = 0; i < n_axes; i++) total *= dims[i];
        for(long i = 0; i < total; i++) {
            fprintf(fp, "%.15g\n", data[i]);
        }
    }

    fclose(fp);
    return 0;
}