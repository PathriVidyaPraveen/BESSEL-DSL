#ifndef BESSEL_CONST_TABLE_H
#define BESSEL_CONST_TABLE_H

#include <stdio.h>
#include "sema.h"

typedef struct {
    const char *name;
    double value;
} ConstEntry;

typedef struct {
    double hbar;
    int has_hbar;

    double mass;
    int has_mass;

    double dt;
    int has_dt;

    double g;
    int has_g;

    double kinetic_coeff;
    int has_kinetic;

    double nonlinear_coeff;
    int has_nonlinear;

    ConstEntry *entries;
    int n_entries;
    int cap_entries;
} ConstTable;

ConstTable *const_table_build(SemaCtx *ctx, const SemProgram *p);
void const_table_print(const ConstTable *tbl, FILE *out);
void const_table_free(ConstTable *tbl);

#endif
