#include <stdlib.h>
#include <string.h>
#include "stencil.h"
#include "ast_expr.h"

void expr_print(const Node *n, FILE *out) {
    if (!n) return;
    switch (n->kind) {
    case K_INT_LIT:
        fprintf(out, "%lld", (long long)n->ival);
        break;
    case K_REAL_LIT:
        fprintf(out, "%g", n->fval);
        break;
    case K_BOOL_LIT:
        fprintf(out, "%s", n->ival ? "true" : "false");
        break;
    case K_CONST:
    case K_IDENT:
        fprintf(out, "%s", n->sval ? n->sval : "?");
        break;
    case K_UNOP:
        fprintf(out, "%s", n->sval ? n->sval : "");
        expr_print(n->kids[0], out);
        break;
    case K_BINOP:
        fprintf(out, "(");
        expr_print(n->kids[0], out);
        fprintf(out, " %s ", n->sval ? n->sval : "?");
        expr_print(n->kids[1], out);
        fprintf(out, ")");
        break;
    case K_CALL:
        fprintf(out, "%s(", n->sval ? n->sval : "?");
        if (n->nkids > 0 && n->kids[0]) {
            Node *args = n->kids[0];
            for (int k = 0; k < args->nkids; k++) {
                if (k > 0) fprintf(out, ", ");
                expr_print(args->kids[k], out);
            }
        }
        fprintf(out, ")");
        break;
    case K_INDEX:
        expr_print(n->kids[0], out);
        fprintf(out, "[");
        expr_print(n->kids[1], out);
        fprintf(out, "]");
        break;
    case K_ANNOT:
        expr_print(n->kids[0], out);
        break;
    default:
        if (n->sval) fprintf(out, "%s", n->sval);
        else fprintf(out, "?");
        break;
    }
}

StencilIR *stencil_ir_build(SemaCtx *ctx, const SemProgram *p) {
    if (!p) return NULL;
    StencilIR *ir = calloc(1, sizeof *ir);
    if (!ir) return NULL;

    ir->eq_class = p->eq_class ? p->eq_class : "none";
    ir->governed = p->governed;
    ir->constants = const_table_build(ctx, p);

  
    ir->n_axes = p->n_axes;
    int is_periodic = (p->boundary.kind == SEM_BND_PERIODIC);
    ir->total_points = (p->n_axes > 0) ? 1 : 0;

    if (p->n_axes > 0) {
        ir->axes = calloc((size_t)p->n_axes, sizeof *ir->axes);
        for (int k = 0; k < p->n_axes; k++) {
            StencilAxis *ax = &ir->axes[k];
            ax->name = p->axes[k].name;
            ax->lo = p->axes[k].lo;
            ax->hi = p->axes[k].hi;
            ax->step = p->axes[k].step;
            ax->is_periodic = is_periodic;
            double dx = ax->step;
            ax->M = (long)((ax->hi - ax->lo) / dx + 0.5);
            ax->N = is_periodic ? ax->M : (ax->M + 1);

            double inv_dx2 = 1.0 / (dx * dx);
            ax->lap_weights[0] = 1.0 * inv_dx2;   
            ax->lap_weights[1] = -2.0 * inv_dx2;  
            ax->lap_weights[2] = 1.0 * inv_dx2;  

            ir->total_points *= ax->N;
        }
    }

   
    ir->n_pot = 0;
    for (int k = 0; k < p->n_terms; k++) {
        if (p->terms[k].kind == SEM_TERM_POTENTIAL) ir->n_pot++;
        else if (p->terms[k].kind == SEM_TERM_NONLINEAR) {
           
            ir->nonlinear_coeff = ir->has_nonlinear ? ir->nonlinear_coeff + p->terms[k].value : p->terms[k].value;
            ir->has_nonlinear = 1;
        }
    }
    if (ir->n_pot > 0) {
        ir->pot_exprs = calloc((size_t)ir->n_pot, sizeof *ir->pot_exprs);
        int pi = 0;
        for (int k = 0; k < p->n_terms; k++) {
            if (p->terms[k].kind == SEM_TERM_POTENTIAL) {
                ir->pot_exprs[pi++] = p->terms[k].coeff;
            }
        }
    }

    Node *v_comb = NULL;
    if (ir->n_pot == 1) {
        v_comb = ir->pot_exprs[0];
    } else if (ir->n_pot > 1) {
        v_comb = ir->pot_exprs[0];
        for (int k = 1; k < ir->n_pot; k++) {
            v_comb = ex_binop("+", 1, 1, v_comb, ir->pot_exprs[k]);
        }
    }

   
    int d = ir->n_axes > 0 ? ir->n_axes : 1;
    double kcoeff = ir->constants->has_kinetic ? ir->constants->kinetic_coeff : -0.5;

    Node *pot_shared = NULL;
    if (v_comb) {
        if (d > 1) {
            pot_shared = ex_binop("/", 1, 1, v_comb, nd_int(K_INT_LIT, "IntLit", 1, 1, d));
        } else {
            pot_shared = v_comb;
        }
    }

    if (ir->n_axes > 0) {
        ir->h_axes = calloc((size_t)ir->n_axes, sizeof *ir->h_axes);
        for (int k = 0; k < ir->n_axes; k++) {
            StencilAxisH *ha = &ir->h_axes[k];
            ha->axis_name = ir->axes[k].name;
            ha->d = d;
            ha->pot_expr = pot_shared;
            for (int w = 0; w < 3; w++) {
                ha->kinetic_weight[w] = kcoeff * ir->axes[k].lap_weights[w];
            }
        }
    }

   
    ir->boundary.kind = p->boundary.kind;
    ir->boundary.field = p->boundary.field ? p->boundary.field : ir->governed;
    ir->boundary.dirichlet_val = p->boundary.value;
    ir->boundary.absorb_width = p->boundary.width;
    ir->boundary.absorb_strength = p->boundary.strength;

    
    ir->has_time = p->has_time;
    ir->t0 = p->t0;
    ir->t1 = p->t1;
    ir->dt = p->dt;
    ir->nsteps = p->nsteps;

   
    ir->n_observables = p->n_observables;
    if (p->n_observables > 0) {
        ir->observables = calloc((size_t)p->n_observables, sizeof *ir->observables);
        for (int k = 0; k < p->n_observables; k++) {
            ir->observables[k].name = p->observables[k].name;
            ir->observables[k].is_field = p->observables[k].is_field;
            Node *dcl = p->observables[k].decl;
            ir->observables[k].expr = (dcl && dcl->nkids > 0) ? dcl->kids[0] : NULL;
        }
    }

    return ir;
}

void stencil_ir_print(const StencilIR *ir, FILE *out) {
    if (!ir) return;

    fprintf(out, "=== Stencil IR ===\n");
    fprintf(out, "Equation Class: %s\n", ir->eq_class);
    if (ir->governed) fprintf(out, "Governed Field: %s\n", ir->governed);

 
    const_table_print(ir->constants, out);


    fprintf(out, "Spatial Discretization (Grid):\n");
    fprintf(out, "  Dimensions: %d\n", ir->n_axes);
    for (int k = 0; k < ir->n_axes; k++) {
        const StencilAxis *ax = &ir->axes[k];
        fprintf(out, "  Axis '%s': [%g, %g] step %g\n", ax->name, ax->lo, ax->hi, ax->step);
        fprintf(out, "    Intervals M = %ld, Grid Points N = %ld (%s)\n",
                ax->M, ax->N, ax->is_periodic ? "periodic: N = M" : "non-periodic: N = M + 1");
        fprintf(out, "    Laplacian 3-point weights [1, -2, 1]/dx^2: [%g, %g, %g]\n",
                ax->lap_weights[0], ax->lap_weights[1], ax->lap_weights[2]);
    }
    fprintf(out, "  Total Grid Points: %ld\n", ir->total_points);


    fprintf(out, "Per-Axis Hamiltonian (Spec 3.15, H = sum H_alpha):\n");
    for (int k = 0; k < ir->n_axes; k++) {
        const StencilAxisH *ha = &ir->h_axes[k];
        fprintf(out, "  Axis '%s':\n", ha->axis_name);
        fprintf(out, "    Kinetic weights: [%g, %g, %g]\n",
                ha->kinetic_weight[0], ha->kinetic_weight[1], ha->kinetic_weight[2]);
        fprintf(out, "    Shared potential (V/%d): ", ha->d);
        if (ha->pot_expr) {
            expr_print(ha->pot_expr, out);
            fputc('\n', out);
        } else {
            fprintf(out, "0\n");
        }
    }

   
    if (ir->n_pot > 0) {
        fprintf(out, "Potential Terms (%d):\n", ir->n_pot);
        for (int k = 0; k < ir->n_pot; k++) {
            fprintf(out, "  V_%d = ", k + 1);
            expr_print(ir->pot_exprs[k], out);
            fputc('\n', out);
        }
    }
    if (ir->has_nonlinear) {
        fprintf(out, "Nonlinear Term (GPE interaction):\n");
        fprintf(out, "  Coefficient g = %g\n", ir->nonlinear_coeff);
    }


    fprintf(out, "Boundary Encoding:\n");
    switch (ir->boundary.kind) {
    case SEM_BND_PERIODIC:
        fprintf(out, "  Type: periodic (wrap-around stencil)\n");
        break;
    case SEM_BND_DIRICHLET:
        fprintf(out, "  Type: dirichlet\n");
        fprintf(out, "  Fixed boundary value: %g\n", ir->boundary.dirichlet_val);
        break;
    case SEM_BND_ABSORBING:
        fprintf(out, "  Type: absorbing\n");
        fprintf(out, "  Layer width = %g, strength = %g\n",
                ir->boundary.absorb_width, ir->boundary.absorb_strength);
        fprintf(out, "  Damping profile: W(x) = %g * (depth / %g)^2 in layer, 0 elsewhere\n",
                ir->boundary.absorb_strength, ir->boundary.absorb_width);
        break;
    default:
        fprintf(out, "  Type: none\n");
        break;
    }


    if (ir->has_time) {
        fprintf(out, "Time Evolution (evolve):\n");
        fprintf(out, "  from %g to %g, step %g (%ld steps)\n",
                ir->t0, ir->t1, ir->dt, ir->nsteps);
    }


    fprintf(out, "Observables (%d):\n", ir->n_observables);
    for (int k = 0; k < ir->n_observables; k++) {
        const StencilObs *obs = &ir->observables[k];
        fprintf(out, "  %s (%s) = ", obs->name, obs->is_field ? "field" : "scalar");
        if (obs->expr) expr_print(obs->expr, out);
        fputc('\n', out);
    }
}

void stencil_ir_free(StencilIR *ir) {
    if (!ir) return;
    if (ir->constants) const_table_free(ir->constants);
    free(ir->axes);
    free(ir->h_axes);
    free(ir->pot_exprs);
    free(ir->observables);
    free(ir);
}
