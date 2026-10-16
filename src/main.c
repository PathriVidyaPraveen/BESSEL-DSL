#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ast.h"
#include "bessel_parser.tab.h"

const char *g_filename = "<input>";

int main(int argc, char **argv) {
    FILE *f;
    int rc, ok;

    if (argc != 2) {
        fprintf(stderr, "Usage: %s <input.bessel>\n", argc > 0 ? argv[0] : "bessel");
        return 2;
    }

    f = fopen(argv[1], "r");
    if (!f) {
        fprintf(stderr, "Error: cannot open file '%s': %s\n", argv[1],
                strerror(errno));
        return 1;
    }

    g_filename = argv[1];
    yyin = f;

    rc = yyparse();
    ok = (rc == 0 && error_count == 0);

    if (ok) {
        node_print(ast_root, stdout);
    } else {
        fprintf(stderr, "%s: %d error(s); no AST produced\n", g_filename,
                error_count > 0 ? error_count : 1);
    }

    node_free(ast_root);
    ast_root = NULL;
    fclose(f);
    yylex_destroy();

    return ok ? 0 : 1;
}

