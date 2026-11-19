#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "bessel_runtime.h"

static const int64_t *desc_sizes(const void *d) { return (const int64_t *)d + 3; }
static const void *desc_aligned(const void *d) { return ((const void *const *)d)[1]; }
static int64_t desc_offset(const void *d) { return ((const int64_t *)d)[2]; }

static void copy_name(char *dst, size_t cap, const void *desc) {
    int64_t n = desc_sizes(desc)[0];
    const char *src = (const char *)desc_aligned(desc) + desc_offset(desc);
    if (n < 0) n = 0;
    if ((size_t)n >= cap) n = (int64_t)cap - 1;
    memcpy(dst, src, (size_t)n);
    dst[n] = '\0';
}

void bessel_print_scalar_mr(int64_t name_rank, void *name_desc, double v) {
    char name[256];
    (void)name_rank;
    copy_name(name, sizeof name, name_desc);
    bessel_print_scalar(name, v);
}

void bessel_print_scalar_complex_mr(int64_t name_rank, void *name_desc, double re, double im) {
    char name[256];
    (void)name_rank;
    copy_name(name, sizeof name, name_desc);
    bessel_print_scalar_complex(name, re, im);
}

void bessel_write_field_mr(int64_t name_rank, void *name_desc, int64_t rank, void *desc) {
    char name[256];
    long dims[8];
    int n_axes = (int)rank - 1;
    const int64_t *sizes = desc_sizes(desc);
    (void)name_rank;
    copy_name(name, sizeof name, name_desc);
    if (n_axes < 1 || n_axes > 8 || sizes[rank - 1] != 1) {
        fprintf(stderr, "bessel runtime: cannot write field '%s' (bad shape)\n", name);
        return;
    }
    for (int j = 0; j < n_axes; j++) dims[j] = (long)sizes[n_axes - 1 - j];
    const double *data = (const double *)desc_aligned(desc) + desc_offset(desc);
    bessel_write_field_csv(name, data, dims, n_axes);
}

/* A complex and / or multi-component field, as a real buffer with
 * ncomp * (is_complex ? 2 : 1) values per grid point in the last dimension. */
void bessel_write_field_ext_mr(int64_t name_rank, void *name_desc, int64_t rank, void *desc,
                               int64_t ncomp, int64_t is_complex) {
    char name[256];
    long dims[8];
    int n_axes = (int)rank - 1;
    const int64_t *sizes = desc_sizes(desc);
    (void)name_rank;
    copy_name(name, sizeof name, name_desc);
    if (n_axes < 1 || n_axes > 8 || ncomp < 1 ||
        sizes[rank - 1] != ncomp * (is_complex ? 2 : 1)) {
        fprintf(stderr, "bessel runtime: cannot write field '%s' (bad shape)\n", name);
        return;
    }
    for (int j = 0; j < n_axes; j++) dims[j] = (long)sizes[n_axes - 1 - j];
    const double *data = (const double *)desc_aligned(desc) + desc_offset(desc);
    bessel_write_field_csv_ext(name, data, dims, n_axes, (long)ncomp, is_complex != 0);
}