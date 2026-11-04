#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ast.h"
#include "bessel_parser.tab.h"
#include "sema.h"
#include "stencil.h"
#include "bessel_frontend.h"

const char *g_filename = "<input>";

struct BesselFrontend {
    FILE *file;
    SemaCtx *ctx;
};

static void cleanup(SemaCtx *ctx, FILE *f) {
    if (ctx) sema_destroy(ctx);
    node_free(ast_root);
    ast_root = NULL;
    if (f) fclose(f);
    yylex_destroy();
}

BesselFrontend *bessel_frontend_open(const char *path, int *status) {
    int dummy;
    if (!status) status = &dummy;
    *status = 0;
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "Error: cannot open file '%s': %s\n", path, strerror(errno));
        *status = 1;
        return NULL;
    }
    g_filename = path;
    yyin = f;
    int rc = yyparse();
    if (rc != 0 || error_count != 0) {
        fprintf(stderr, "%s: %d error(s); no AST produced\n", g_filename, error_count > 0 ? error_count : 1);
        *status = 1;
        cleanup(NULL, f);
        return NULL;
    }

    SemaCtx *ctx = sema_create(ast_root, g_filename);
    ctx->skip_program_checks = 0;
    int errors = sema_run(ctx);
    if (errors != 0) {
        fprintf(stderr, "%s: %d semantic error(s)\n", g_filename, errors);
        *status = 3;
        cleanup(ctx, f);
        return NULL;
    }

    BesselFrontend *fe = (BesselFrontend *)malloc(sizeof(*fe));
    fe->file = f;
    fe->ctx = ctx;
    return fe;
}

void bessel_frontend_print_stencil(const BesselFrontend *fe, FILE *out) {
    StencilIR *ir = stencil_ir_build(fe->ctx, sema_program(fe->ctx));
    stencil_ir_print(ir, out);
    stencil_ir_free(ir);
}

void bessel_frontend_close(BesselFrontend *fe) {
    if (!fe) return;
    cleanup(fe->ctx, fe->file);
    free(fe);
}
