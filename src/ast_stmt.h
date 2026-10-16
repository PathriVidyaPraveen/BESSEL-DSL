//defines AST node kinds for blocks, conditional statements
// loops, return statements, assignments, function calls
#ifndef BESSEL_AST_STMT_H
#define BESSEL_AST_STMT_H

#include "ast.h"
#include "ast_expr.h"
#include "ast_decl.h"

typedef enum {
    K_BLOCK = 300,//represents a block containing a list of statements
    K_IF,//represents if statement with condition, then part and else part
    K_FOR,//for loop with initialisation, condition, update and body
    K_WHILE,//while loop with condition and body
    K_DO_WHILE,//do-while loop with body and condition
    K_RETURN,//return statement with an optional expression
    K_PRINT,//print statement containing one or more arguments
    K_STRING_LIT,//stores a string literal that is used as an argument to print
    K_ASSIGN,//represents an assignment to a variable or array element using an assignment operator
    K_CALL_STMT//represents a function call used as a statement
} StmtKind;

//creates an Assign node and stores the assignment operator
static inline Node *st_assign(char *op, int line, int col, Node *lv, Node *rhs) {
    Node *n = nd2(K_ASSIGN, "Assign", line, col, lv, rhs);
    n->sval = op;
    return n;
}

//creates an If node with the condition, then-part, and else-part
static inline Node *st_if(int line, int col, Node *c, Node *t, Node *e) {
    Node *n = nd(K_IF, "If", line, col);
    node_add(n, c); node_add(n, t); node_add(n, e);
    return n;
}

//creates a For node with initialization, condition, update, and body
static inline Node *st_for(int line, int col, Node *init, Node *cond, Node *upd, Node *body) {
    Node *n = nd(K_FOR, "For", line, col);
    node_add(n, init); node_add(n, cond); node_add(n, upd); node_add(n, body);
    return n;
}

#endif
