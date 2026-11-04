#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ast.h"
#include "bessel_parser.tab.h"
#include "sema.h"
#include "stencil.h"

const char *g_filename = "<input>";

static void usage(const char *prog){
    fprintf(stderr,"Usage: %s [--parse-only] [--no-program-checks] [--emit-stencil] <input.bessel>\n", prog);
}

int main(int argc, char **argv){
    const char *prog = argc > 0 ? argv[0] : "bessel";
    const char *path = NULL;
    int parse_only = 0;
    int no_program_checks = 0;
    int emit_stencil = 0;
    for(int k = 1; k < argc; k++){
        if(strcmp(argv[k], "--parse-only") == 0){
            parse_only = 1;
        }
        else if(strcmp(argv[k], "--no-program-checks") == 0){
            // skip whole program rules, for declaration only test files
            no_program_checks = 1;
        }
        else if(strcmp(argv[k], "--emit-stencil") == 0){
            emit_stencil = 1;
        }
        else if(!path){
            path = argv[k];
        }
        else{
            usage(prog);
            return 2;
        }
    }
    if(!path){
        usage(prog);
        return 2;
    }

    FILE *f = fopen(path,"r");
    if(!f){
        fprintf(stderr, "Error: cannot open file '%s': %s\n", path,strerror(errno));
        return 1;
    }
    // lexical analysis and syntax analysis
    g_filename = path;
    yyin = f;
    int rc = yyparse();
    int parsed = (rc == 0 &&error_count == 0);
    int status = 0;
    if(!parsed){
        fprintf(stderr, "%s: %d error(s); no AST produced\n", g_filename, error_count > 0 ? error_count : 1);
        status = 1;
    }else if(parse_only){
        node_print(ast_root,stdout);
    }else{
        // semnatic analysis
        SemaCtx *ctx = sema_create(ast_root, g_filename);
        ctx->skip_program_checks = no_program_checks;
        int errors = sema_run(ctx);
        if(errors == 0){
            if(emit_stencil){
                StencilIR *ir = stencil_ir_build(ctx, sema_program(ctx));
                stencil_ir_print(ir, stdout);
                stencil_ir_free(ir);
            } 
            else {
                sema_dump_typed_ast(ctx,stdout);
                fputc('\n',stdout);
                sema_program_print(sema_program(ctx),stdout);
            }
        }
        else{
            fprintf(stderr, "%s: %d semantic error(s)\n", g_filename,errors);
            status = 3;
        }
        sema_destroy(ctx);
    }
    node_free(ast_root);
    ast_root = NULL;
    fclose(f);
    yylex_destroy();
    return status;
}