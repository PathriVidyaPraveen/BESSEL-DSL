#ifndef BESSEL_AST_H
#define BESSEL_AST_H

#include <stdint.h>
#include <stdio.h>

#define NK_P1_BASE 0   
#define NK_P2_BASE 100 
#define NK_P3_BASE 200 
#define NK_P4_BASE 300
#define NK_P5_BASE 400 
#define NK_P6_BASE 500 


enum {
    NK_PROGRAM = NK_P1_BASE + 1, 
    NK_LIST    = NK_P1_BASE + 2, 
    NK_EMPTY   = NK_P1_BASE + 3, 
    NK_ERROR   = NK_P1_BASE + 4 
};


typedef enum {
    VAL_NONE = 0,
    VAL_INT, 
    VAL_REAL, 
    VAL_STR   
} ValueType;

typedef struct Node {
    int kind;            
    const char *kind_name; 
    int line, column;    
    ValueType vtype;     
    union {
        int64_t ival;
        double fval;
        char *sval;       
    } val;
    struct Node **children;
    int nchild;
    int cap;              
} Node;


#define ND_LOC(loc) (loc).first_line, (loc).first_column



Node *nd(int kind, const char *kind_name, int line, int col);


Node *node_add_child(Node *parent, Node *child);


Node *nd1(int kind, const char *kind_name, int line, int col, Node *a);
Node *nd2(int kind, const char *kind_name, int line, int col, Node *a, Node *b);
Node *nd3(int kind, const char *kind_name, int line, int col, Node *a, Node *b,
          Node *c);


Node *lst(int kind, const char *kind_name, int line, int col);
Node *lst1(int kind, const char *kind_name, int line, int col, Node *first);
Node *lst_add(Node *list, Node *item);


Node *nd_int(int kind, const char *kind_name, int line, int col, int64_t v);
Node *nd_real(int kind, const char *kind_name, int line, int col, double v);

Node *nd_str(int kind, const char *kind_name, int line, int col, char *s);


Node *nd_empty(int line, int col);


void node_print(const Node *node, FILE *out);

void node_free(Node *node);

#endif 

