#include <stdlib.h>
#include <string.h>
#include "ast.h"

static void *xmalloc(size_t n) {
    void *p = calloc(1, n);
    if (!p) { fprintf(stderr, "out of memory\n"); exit(2); }
    return p;
}

Node *nd(int kind, const char *name, int line, int col) {
    Node *n = xmalloc(sizeof *n);
    n->kind = kind; n->name = name; n->line = line; n->column = col;
    return n;
}

Node *node_add(Node *parent, Node *child) {
    if (!child) return parent;
    if (parent->nkids == parent->cap) {
        parent->cap = parent->cap ? parent->cap * 2 : 4;
        parent->kids = realloc(parent->kids, (size_t)parent->cap * sizeof *parent->kids);
        if (!parent->kids) { fprintf(stderr, "out of memory\n"); exit(2); }
    }
    parent->kids[parent->nkids++] = child;
    return parent;
}

Node *nd1(int kind, const char *name, int line, int col, Node *a) {
    return node_add(nd(kind, name, line, col), a);
}

Node *nd2(int kind, const char *name, int line, int col, Node *a, Node *b) {
    return node_add(node_add(nd(kind, name, line, col), a), b);
}

Node *nd_int(int kind, const char *name, int line, int col, int64_t v) {
    Node *n = nd(kind, name, line, col);
    n->ival = v; n->has_ival = 1;
    return n;
}

Node *nd_real(int kind, const char *name, int line, int col, double v) {
    Node *n = nd(kind, name, line, col);
    n->fval = v; n->has_fval = 1;
    return n;
}

Node *nd_str(int kind, const char *name, int line, int col, char *s) {
    Node *n = nd(kind, name, line, col);
    n->sval = s;
    return n;
}

Node *lst(int kind, const char *name, int line, int col) {
    return nd(kind, name, line, col);
}

Node *lst1(int kind, const char *name, int line, int col, Node *first) {
    return node_add(nd(kind, name, line, col), first);
}

Node *lst_add(Node *list, Node *child) {
    return node_add(list, child);
}

void node_free(Node *n) {
    if (!n) return;
    for (int i = 0; i < n->nkids; i++) node_free(n->kids[i]);
    free(n->kids);
    free(n->sval);
    free(n);
}

static void print_rec(const Node *n, FILE *out, const char *prefix, int last, int root) {
    if (!root) {
        fprintf(out, "%s%s", prefix, last ? "└── " : "├── ");
    }
    fprintf(out, "%s", n->name ? n->name : "?");
    if (n->sval)     fprintf(out, " %s", n->sval);
    if (n->has_ival) fprintf(out, " %lld", (long long)n->ival);
    if (n->has_fval) fprintf(out, " %g", n->fval);
    fprintf(out, "  @%d:%d\n", n->line, n->column);

    char next[512];
    snprintf(next, sizeof next, "%s%s",
             root ? "" : prefix,
             root ? "" : (last ? "   " : "│  "));
    for (int i = 0; i < n->nkids; i++)
        print_rec(n->kids[i], out, next, i == n->nkids - 1, 0);
}

void node_print(const Node *n, FILE *out) {
    if (n) print_rec(n, out, "", 1, 1);
}
