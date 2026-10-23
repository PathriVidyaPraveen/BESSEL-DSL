
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sema.h"

static int fails = 0;

#define CHECK(c) do { \
    if (!(c)) { \
        fails++; \
        printf("FAIL line %d: %s\n", __LINE__, #c); \
    } \
} while (0)

//creates an integer literal node for testing
static Node *lit_i(int64_t v) {
    return nd_int(K_INT_LIT, "IntLit", 1, 1, v);
}

//creates a boolean literal node for testing
static Node *lit_b(int v) {
    return nd_int(K_BOOL_LIT, "BoolLit", 1, 1, v);
}

//creates an identifier node with the given name
static Node *ident(const char *name) {
    return nd_str(K_IDENT, "Ident", 1, 1, ex_strdup(name));
}

//creates an empty node for optional syntax
static Node *empty_node(void) {
    return dc_empty(1, 1);
}

//creates an empty list of dimensions
static Node *dims_empty(void) {
    return lst(K_DIM_LIST, "DimList", 1, 1);
}

//creates a variable declaration with an optional initializer
static Node *var_decl(const char *name, const char *type, Node *init) {
    return dc_var_decl(ex_strdup(name), 1, 1, dc_type(type, 1, 1), dims_empty(), init ? init : empty_node());
}

//creates an assignment statement using the given operator
static Node *assignment(const char *op, Node *lhs, Node *rhs) {
    return st_assign(ex_strdup(op), 1, 1, lhs, rhs);
}

//runs the statement semantic analysis tests
int main(void) {
    Node *root = lst(NK_PROGRAM, "Program", 1, 1);
    SemaCtx *ctx = sema_create(root, "test_sema_stmt");
    {
        Node *d = var_decl("number", "real", lit_i(5));
        Type *t = sema_check_var_decl(ctx, d);
        CHECK(t != NULL && !type_is_error(t));
        CHECK(t->kind == TY_VALUE && t->scalar == SC_REAL);
    }
    {
        int before = ctx->errors;
        Node *d = var_decl("bad_number", "int", lit_b(1));
        Type *t = sema_check_var_decl(ctx, d);
        CHECK(type_is_error(t));
        CHECK(ctx->errors > before);
    }
    {
        int before = ctx->errors;
        Node *init = lst(K_INIT_LIST, "InitList", 1, 1);
        Node *d = var_decl("bad_list", "int", init);
        Type *t = sema_check_var_decl(ctx, d);
        CHECK(type_is_error(t));
        CHECK(ctx->errors > before);
    }
    {
        int before = ctx->errors;
        Node *stmt = st_if(1, 1, lit_i(1),
                           nd(K_BLOCK, "Block", 1, 1),
                           empty_node());
        sema_check_stmt(ctx, stmt);
        CHECK(ctx->errors > before);
    }
    {
        int before = ctx->errors;
        Node *stmt = nd2(K_WHILE, "While", 1, 1, lit_i(3),
                         nd(K_BLOCK, "Block", 1, 1));
        sema_check_stmt(ctx, stmt);
        CHECK(ctx->errors > before);
    }
    {
        int before = ctx->errors;
        Node *stmt = nd1(K_RETURN, "Return", 1, 1, lit_i(1));
        sema_check_stmt(ctx, stmt);
        CHECK(ctx->errors > before);
    }
    {
        int before = ctx->errors;
        Node *stmt = nd(K_PRINT, "Print", 1, 1);
        sema_check_stmt(ctx, stmt);
        CHECK(ctx->errors > before);
    }
    {
        int before = ctx->errors;
        Node *stmt = nd(K_CALL_STMT, "CallStmt", 1, 1);
        sema_check_stmt(ctx, stmt);
        CHECK(ctx->errors > before);
    }
    {
        int before = ctx->errors;
        Node *stmt = assignment("=", ident("unknown_variable"), lit_i(1));
        sema_check_stmt(ctx, stmt);
        CHECK(ctx->errors > before);
    }
    if (fails) {
        printf("%d check(s) FAILED\n", fails);
    } else {
        printf("all checks passed\n");
    }
    sema_destroy(ctx);
    node_free(root);
    return fails ? 1 : 0;
}
