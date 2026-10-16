#include "ast.h"

#include <stdlib.h>
#include <string.h>


static void die_oom(void) {

    fprintf(stderr, "fatal: out of memory while building the AST\n");
    exit(2);
}

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n,  sz);

    if (!p) die_oom();
    return p;
}

static void *xrealloc(void  *old, size_t sz) {
    void *p = realloc(old, sz);
    if (!p) die_oom();
    return p;
}


Node *nd(int  kind, const char *kind_name, int line, int  col ) {
    Node *n = (Node *)xcalloc(1, sizeof(Node));
    n->kind = kind;
    
    n->kind_name = kind_name ? kind_name : "?";
    n->line = line;
    n->column = col;
    n->vtype = VAL_NONE;
    n->children = NULL;
    n->nchild = 0;
    n->cap = 0;
    return n;
}

Node *node_add_child(Node *parent, Node *child) {
    if (!parent) {
        node_free(child);
        return NULL;
    }
    if (!child) {
       
        child = nd(NK_ERROR, "Error", parent->line, parent->column);
    }
    if (parent->nchild == parent->cap) {
        int newcap = parent->cap ? parent->cap * 2 : 4;
        parent->children =
            (Node **)xrealloc(parent->children, (size_t)newcap * sizeof(Node *));
        parent->cap = newcap;
    }
    parent->children[parent->nchild++] = child;
    return parent;
}

Node *nd1(int kind, const char *kind_name, int line, int col, Node *a) {
    Node *n = nd(kind, kind_name, line, col);
    node_add_child(n, a);
    return n;
}

Node *nd2(int kind, const char *kind_name, int line, int col, Node *a,
          Node *b) {
    Node *n = nd(kind, kind_name, line, col);
    node_add_child(n, a);
    node_add_child(n, b);
    return n;
}

Node *nd3(int kind, const char *kind_name, int line, int col, Node *a, Node *b,
          Node *c) {
    Node *n = nd(kind, kind_name, line, col);
    node_add_child(n, a);
    node_add_child(n, b);
    node_add_child(n, c);
    return n;
}

Node *lst(int kind, const char *kind_name, int line, int col) {
    return nd(kind, kind_name, line, col);
}

Node *lst1(int kind, const char *kind_name, int line, int col, Node *first) {
    Node *l = lst(kind, kind_name, line, col);
    node_add_child(l, first);
    return l;
}

Node *lst_add(Node *list, Node *item) { return node_add_child(list, item); }

Node *nd_int(int kind, const char *kind_name, int line, int col, int64_t v) {
    Node *n = nd(kind, kind_name, line, col);
    n->vtype = VAL_INT;
    n->val.ival = v;
    return n;
}

Node *nd_real(int kind, const char *kind_name, int line, int col, double v) {
    Node *n = nd(kind, kind_name, line, col);
    n->vtype = VAL_REAL;
    n->val.fval = v;
    return n;
}

Node *nd_str(int kind, const char *kind_name, int line, int col, char *s) {
    Node *n = nd(kind, kind_name, line, col);
    n->vtype = VAL_STR;
    n->val.sval = s; /* ownership transferred */
    return n;
}

Node *nd_empty(int line, int col) { return nd(NK_EMPTY, "Empty", line, col); }


static void print_escaped(const char *s, FILE *out) {
    fputc('"', out);
    for (; s && *s; s++) {
        unsigned char c = (unsigned char)*s;
        switch (c) {
        case '"':  fputs("\\\"", out); break;
        case '\\': fputs("\\\\", out); break;
        case '\n': fputs("\\n", out); break;
        case '\t': fputs("\\t", out); break;
        case '\r': fputs("\\r", out); break;
        default:
            if (c < 0x20 || c == 0x7f)
                fprintf(out, "\\x%02X", c);
            else
                fputc(c, out);
        }
    }
    fputc('"', out);
}

static void print_real(double v, FILE *out) {
    char buf[64];
    int prec;
    for (prec = 15; prec <= 17; prec++) {
        snprintf(buf, sizeof buf, "%.*g", prec, v);
        if (strtod(buf, NULL) == v) break;
    }
    fputs(buf, out);
}

static void print_rec(const Node *n, FILE *out, int depth) {
    int i;
    for (i = 0; i < depth; i++) fputs("  ", out);
    if (!n) {
        fputs("(null)\n", out);
        return;
    }
    fprintf(out, "%s [%d:%d]", n->kind_name ? n->kind_name : "?", n->line,
            n->column);
    switch (n->vtype) {
    case VAL_INT:
        fprintf(out, " %lld", (long long)n->val.ival);
        break;
    case VAL_REAL:
        fputc(' ', out);
        print_real(n->val.fval, out);
        break;
    case VAL_STR:
        fputc(' ', out);
        print_escaped(n->val.sval, out);
        break;
    case VAL_NONE:
    default:
        break;
    }
    fputc('\n', out);
    for (i = 0; i < n->nchild; i++) print_rec(n->children[i], out, depth + 1);
}

void node_print(const Node *node, FILE *out) { print_rec(node, out, 0); }

void node_free(Node *node) {
    int i;
    if (!node) return;
    for (i = 0; i < node->nchild; i++) node_free(node->children[i]);
    free(node->children);
    if (node->vtype == VAL_STR) free(node->val.sval);
    free(node);
}

