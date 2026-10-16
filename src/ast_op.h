#ifndef BESSEL_AST_OP_H
#define BESSEL_AST_OP_H
 
#include "ast.h"
#include "ast_expr.h"
 
typedef enum {
    K_OPERATOR = 500,// sval = operator name, kid = defining expr
    K_OBSERVABLE, // sval = observable name, kid = defining expr
    K_SYMMETRY,// sval = field name, kid = SymKind
    K_SYM_KIND // sval = "even" | "odd"
} OpKind;
 
// operator H = kinetic(m) + potential(V);
static inline Node *op_operator(char *name,int line,int col,Node *rhs){
    Node *n = nd_str(K_OPERATOR,"Operator",line,col,name);
    node_add(n,rhs);
    return n;
}
 
// observable energy = expectation(H, psi);
static inline Node *op_observable(char *name,int line,int col,Node *rhs){
    Node *n = nd_str(K_OBSERVABLE,"Observable",line,col,name);
    node_add(n,rhs);
    return n;
}
 
// symmetry V : even;
static inline Node *op_symmetry(char *name,int line,int col,Node *kind){
    Node *n = nd_str(K_SYMMETRY,"Symmetry",line,col,name);
    node_add(n,kind);
    return n;
}
 
#endif
