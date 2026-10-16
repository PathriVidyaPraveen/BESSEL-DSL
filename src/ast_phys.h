#ifndef BESSEL_AST_PHYS_H
#define BESSEL_AST_PHYS_H

#include "ast.h"
#include "ast_expr.h"
#include "ast_decl.h"

// Physics AST node types
typedef enum {
    K_DOMAIN = 400,
    K_FIELD,
    K_INITIAL,
    K_INIT_PLIST,
    K_INIT_PARAM,
    K_EQ_DECL,
    K_BOUNDARY,
    K_BND_PERIODIC,
    K_BND_DIRICHLET,
    K_BND_ABSORB,
    K_ABS_ARG,
    K_EVOLVE
} PhysKind;

// Domain declaration
static inline Node *ph_domain(char *name, int line, int col,
                             Node *low, Node *high, Node *step) {
    Node *n = nd_str(K_DOMAIN, "Domain", line, col, name);
    node_add(n, low);
    node_add(n, high);
    node_add(n, step);
    return n;
}

// Field declaration
static inline Node *ph_field(char *name, int line, int col,
                            Node *type, Node *dims) {
    Node *n = nd_str(K_FIELD, "Field", line, col, name);
    node_add(n, type);
    node_add(n, dims);
    return n;
}

// Initial value of a field
static inline Node *ph_initial(char *name, int line, int col,
                              Node *params, Node *rhs) {
    Node *n = nd_str(K_INITIAL, "Initial", line, col, name);
    node_add(n, params);
    node_add(n, rhs);
    return n;
}

// Parameter in initial declaration
static inline Node *ph_init_param(char *name, int line, int col) {
    return nd_str(K_INIT_PARAM, "InitParam", line, col, name);
}

// Equation declaration
static inline Node *ph_eq(char *cls, int line, int col,
                         Node *lhs, Node *rhs) {
    Node *n = nd_str(K_EQ_DECL, "Equation", line, col, cls);
    node_add(n, lhs);
    node_add(n, rhs);
    return n;
}

// Boundary condition
static inline Node *ph_boundary(char *name, int line, int col, Node *spec) {
    Node *n = nd_str(K_BOUNDARY, "Boundary", line, col, name);
    node_add(n, spec);
    return n;
}

// Argument in absorbing boundary
static inline Node *ph_abs_arg(char *key, int line, int col, Node *val) {
    Node *n = nd_str(K_ABS_ARG, "AbsArg", line, col, key);
    node_add(n, val);
    return n;
}

// Evolution declaration
static inline Node *ph_evolve(char *name, int line, int col,
                             Node *from, Node *to, Node *step) {
    Node *n = nd_str(K_EVOLVE, "Evolve", line, col, name);
    node_add(n, from);
    node_add(n, to);
    node_add(n, step);
    return n;
}

#endif
