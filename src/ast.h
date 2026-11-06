#ifndef BESSEL_AST_H
#define BESSEL_AST_H

#include <stdint.h>
#include <stdio.h>

typedef enum {
    NK_PROGRAM = 1,
    NK_ERROR,
    NK_FIRST_FREE = 100   
} NodeKind;

typedef struct Node Node;

struct Node {
    int      kind;       
    const char *name;    
    int      line, column;
    int64_t  ival;
    double   fval;
    char    *sval;        
    int      has_ival, has_fval;
    Node   **kids;
    int      nkids, cap;
};

#define ND_LOC(l) (l).first_line, (l).first_column

Node *nd (int kind, const char *name, int line, int col);
Node *nd1(int kind, const char *name, int line, int col, Node *a);
Node *nd2(int kind, const char *name, int line, int col, Node *a, Node *b);
Node *nd_int (int kind, const char *name, int line, int col, int64_t v);
Node *nd_real(int kind, const char *name, int line, int col, double v);
Node *nd_str (int kind, const char *name, int line, int col, char *s); 


Node *lst (int kind, const char *name, int line, int col);              
Node *lst1(int kind, const char *name, int line, int col, Node *first); 
Node *lst_add(Node *list, Node *child);
Node *node_add(Node *parent, Node *child);

void  node_free(Node *n);
void  node_print(const Node *n, FILE *out);

extern Node *ast_root;
#endif
