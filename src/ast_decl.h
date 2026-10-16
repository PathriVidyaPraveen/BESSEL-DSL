// each AST node stores its child nodes in fixed order
// we use empty node when an optional part is missing

#ifndef BESSEL_AST_DECL_H
#define BESSEL_AST_DECL_H

#include "ast.h"
#include "ast_expr.h"    //used to copy

typedef enum {
    K_EMPTY = 200,  //used when an optional part of a declaration is not present
    K_TYPE,         //represents datatype
    K_VAR_DECL,     //represents variable declaration
    K_DIM_LIST,     //stores the size expression for each array dimension
    K_FUNC_DEF,     //represents fucntion definition
    K_PARAM_LIST,   //stores all parameters declared in a function
    K_PARAM         //represents one function parameter
} DeclKind;


//creates an Empty node for an optional part that is not present
static inline Node *dc_empty(int line, int col) {
    return nd(K_EMPTY, "Empty", line, col);
}


//creates a Type node and stores a copy of the type name in it
static inline Node *dc_type(const char *t, int line, int col) {
    return nd_str(K_TYPE, "Type", line, col, ex_strdup(t));
}

//creates a VarDecl node => adds the type, dimensions, and initializer
static inline Node *dc_var_decl(char *name, int line, int col,
                                Node *type, Node *dims, Node *init) {
    Node *n = nd_str(K_VAR_DECL, "VarDecl", line, col, name);
    node_add(n, type);
    node_add(n, dims);
    node_add(n, init);
    return n;
}

//creates a FuncDef node => adds the return type, parameters, and function body
static inline Node *dc_func_def(char *name, int line, int col,
                                Node *ret, Node *params, Node *body) {
    Node *n = nd_str(K_FUNC_DEF, "FuncDef", line, col, name);
    node_add(n, ret);
    node_add(n, params);
    node_add(n, body);
    return n;
}

//creates a Param node => adds the parameter's type and stores its name
static inline Node *dc_param(char *name, int line, int col, Node *type, Node *dims) {
    Node *n = nd_str(K_PARAM, "Param", line, col, name);
    node_add(n, type);
    node_add(n, dims);
    return n;
}

#endif