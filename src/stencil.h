#ifndef BESSEL_STENCIL_H
#define BESSEL_STENCIL_H

#include <stdio.h>
#include "sema.h"
#include "const_table.h"

typedef struct {
    const char *name;
    double lo, hi, step;
    long M;                 
    long N;                  
    int is_periodic;
    double lap_weights[3];   
} StencilAxis;

typedef struct {
    const char *axis_name;
    double kinetic_weight[3]; 
    Node *pot_expr;          
    int d;                   
} StencilAxisH;

typedef struct {
    SemBoundaryKind kind;
    const char *field;
    double dirichlet_val;
    double absorb_width;
    double absorb_strength;
} StencilBnd;

typedef struct {
    const char *name;
    int is_field;             
    Node *expr;
} StencilObs;

typedef struct {
    const char *eq_class;
    const char *governed;
    ConstTable *constants;

   
    int n_axes;
    StencilAxis *axes;
    long total_points;

    
    StencilAxisH *h_axes;


    int n_pot;
    Node **pot_exprs;
    double nonlinear_coeff;
    int has_nonlinear;

  
    StencilBnd boundary;


    int has_time;
    double t0, t1, dt;
    long nsteps;


    int n_observables;
    StencilObs *observables;
} StencilIR;

StencilIR *stencil_ir_build(SemaCtx *ctx, const SemProgram *p);
void stencil_ir_print(const StencilIR *ir, FILE *out);
void stencil_ir_free(StencilIR *ir);
void expr_print(const Node *n, FILE *out);

#endif
