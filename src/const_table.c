#include <stdlib.h>
#include <string.h>
#include "const_table.h"

static void add_entry(ConstTable *tbl, const char *name, double val) {
    if(tbl->n_entries == tbl->cap_entries) {
        tbl->cap_entries = tbl->cap_entries ? tbl->cap_entries * 2 : 8;
        tbl->entries = realloc(tbl->entries, (size_t)tbl->cap_entries * sizeof *tbl->entries);
    }
    tbl->entries[tbl->n_entries].name = name;
    tbl->entries[tbl->n_entries].value = val;
    tbl->n_entries++;
}

ConstTable *const_table_build(SemaCtx *ctx, const SemProgram *p) {
    ConstTable *tbl = calloc(1, sizeof *tbl);
    if(!tbl) return NULL;

   
    if(p && p->has_time && p->time_hbar > 0.0) {
        tbl->hbar = p->time_hbar;    /* hbar of i * hbar * ddt(psi) */
        tbl->has_hbar = 1;
    }
    else if(p && p->hbar != 0.0) {
        tbl->hbar = p->hbar;
        tbl->has_hbar = 1;
    }
     else {
        Symbol *sh = sema_lookup(ctx, "hbar");
        double v; Dim d;
        if(sh && sh->decl && sh->decl->nkids >= 3 && sema_const_real(ctx, sh->decl->kids[2], &v, &d)) {
            tbl->hbar = v;
            tbl->has_hbar = 1;
        }
    }

    
    Symbol *sm = sema_lookup(ctx, "mass");
    if(!sm) sm = sema_lookup(ctx, "m");
    if(sm && sm->decl && sm->decl->nkids >= 3) {
        double v; Dim d;
        if(sema_const_real(ctx, sm->decl->kids[2], &v, &d)) {
            tbl->mass = v;
            tbl->has_mass = 1;
        }
    }

    
    if(p && p->has_time && p->dt > 0.0) {
        tbl->dt = p->dt;
        tbl->has_dt = 1;
    }

    
    Symbol *sg = sema_lookup(ctx, "g");
    if(sg && sg->decl && sg->decl->nkids >= 3) {
        double v; Dim d;
        if(sema_const_real(ctx, sg->decl->kids[2], &v, &d)) {
            tbl->g = v;
            tbl->has_g = 1;
        }
    }

    if(p) {
        for(int k = 0; k < p->n_terms; k++) {
            if(p->terms[k].kind == SEM_TERM_KINETIC && !tbl->has_kinetic) {
                tbl->kinetic_coeff = p->terms[k].value;
                tbl->has_kinetic = 1;
            }
             else if(p->terms[k].kind == SEM_TERM_NONLINEAR && tbl->has_nonlinear) {
                tbl->nonlinear_coeff += p->terms[k].value; 
            } 
            else if(p->terms[k].kind == SEM_TERM_NONLINEAR && !tbl->has_nonlinear) {
                tbl->nonlinear_coeff = p->terms[k].value;
                tbl->has_nonlinear = 1;
                if(!tbl->has_g) {
                    tbl->g = p->terms[k].value;
                    tbl->has_g = 1;
                }
            }
        }
    }

  
    if(ctx) {
        for(int k = 0; k < ctx->globals.n; k++) {
            Node *item = ctx->globals.items[k];
            if(item && item->kind == K_VAR_DECL && item->sval && item->nkids >= 3) {
                double v; Dim d;
                if(sema_const_real(ctx, item->kids[2], &v, &d)) {
                    add_entry(tbl, item->sval, v);
                }
            }
        }
    }

    return tbl;
}

void const_table_print(const ConstTable *tbl, FILE *out) {
    if(!tbl) return;
    fprintf(out, "Compile-Time Constants:\n");
    if(tbl->has_hbar) fprintf(out, "  hbar = %g\n", tbl->hbar);
    if(tbl->has_mass) fprintf(out, "  mass = %g\n", tbl->mass);
    if(tbl->has_dt) fprintf(out, "  dt = %g\n", tbl->dt);
    if(tbl->has_g) fprintf(out, "  g = %g\n", tbl->g);
    if(tbl->has_kinetic) fprintf(out, "  kinetic_coeff = %g\n", tbl->kinetic_coeff);
    if(tbl->has_nonlinear) fprintf(out, "  nonlinear_coeff = %g\n", tbl->nonlinear_coeff);

    if(tbl->n_entries > 0) {

        fprintf(out, "  All constants (%d):\n", tbl->n_entries);
        for(int k =0;k < tbl->n_entries; k++) {
            fprintf(out, "    %s = %g\n", tbl->entries[k].name, tbl->entries[k].value);
        }
    }
}

void const_table_free(ConstTable *tbl) {
    if (!tbl) return;
    free(tbl->entries);
    free(tbl);
}
