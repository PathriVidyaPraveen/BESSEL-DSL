%code requires {
#include "ast.h"
}

%code provides {
extern int line_num;
extern int col_num;
extern int error_count;
extern const char *g_filename;
extern Node *ast_root;
extern FILE *yyin;
int yylex(void);
int yylex_destroy(void);
void yyerror(const char *msg);
}

%{
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ast.h" /* the %{ %} prologue precedes %code requires in the .c file */
#include "ast_expr.h" /* Person 2: expression / unit node kinds + helpers */

Node *ast_root = NULL;
%}

%locations
%define parse.error verbose
%expect 0

%union {
    int64_t ival;
    double  fval;
    char   *sval;
    Node   *node;
}

%destructor { node_free($$); } <node>
%destructor { free($$); }      <sval>

%token TOK_INT "int" TOK_REAL "real" TOK_COMPLEX "complex" TOK_BOOL "bool"
%token TOK_FIELD "field" TOK_DOMAIN "domain" TOK_STEP "step"
%token TOK_EQUATION "equation" TOK_INITIAL "initial" TOK_BOUNDARY "boundary"
%token TOK_EVOLVE "evolve" TOK_OPERATOR "operator" TOK_OBSERVABLE "observable"
%token TOK_SYMMETRY "symmetry"
%token TOK_TDSE "TDSE" TOK_TISE "TISE" TOK_GPE "GPE"
%token TOK_IF "if" TOK_ELSE "else" TOK_FOR "for" TOK_WHILE "while" TOK_DO "do"
%token TOK_RETURN "return"
%token TOK_PERIODIC "periodic" TOK_DIRICHLET "dirichlet" TOK_ABSORBING "absorbing"
%token TOK_FROM "from" TOK_TO "to"
%token TOK_KINETIC "kinetic" TOK_POTENTIAL "potential" TOK_MOMENTUM "momentum"
%token TOK_POSITION "position" TOK_LAPLACIAN "laplacian" TOK_GRADIENT "gradient"
%token TOK_DDT "ddt" TOK_INTEGRATE "integrate" TOK_COMMUTATOR "commutator"
%token TOK_EXPECTATION "expectation"
%token TOK_EVEN "even" TOK_ODD "odd"
%token TOK_TRUE "true" TOK_FALSE "false"
%token TOK_ABS "abs" TOK_MIN "min" TOK_MAX "max" TOK_FLOOR "floor" TOK_CEIL "ceil"
%token TOK_SQRT "sqrt" TOK_POW "pow" TOK_EXP "exp" TOK_LOG "log" TOK_LOG10 "log10"
%token TOK_SIN "sin" TOK_COS "cos" TOK_TAN "tan" TOK_ASIN "asin" TOK_ACOS "acos"
%token TOK_ATAN "atan" TOK_ATAN2 "atan2" TOK_SINH "sinh" TOK_COSH "cosh"
%token TOK_TANH "tanh" TOK_IMAG "imag" TOK_ARG "arg" TOK_CONJ "conj"
%token TOK_PRINT "print"
%token TOK_PI "PI" TOK_EULER_CONSTANT "EULER_CONSTANT" TOK_SQRT_2 "SQRT_2"
%token TOK_PLANCK_CONSTANT "PLANCK_CONSTANT"
%token TOK_REDUCED_PLANCK_CONSTANT "REDUCED_PLANCK_CONSTANT"
%token TOK_SPEED_OF_LIGHT "SPEED_OF_LIGHT"
%token TOK_BOLTZMANN_CONSTANT "BOLTZMANN_CONSTANT"
%token TOK_ELEMENTARY_CHARGE "ELEMENTARY_CHARGE"
%token TOK_ELECTRON_MASS "ELECTRON_MASS" TOK_PROTON_MASS "PROTON_MASS"
%token TOK_NEUTRON_MASS "NEUTRON_MASS"
%token TOK_VACUUM_PERMITTIVITY "VACUUM_PERMITTIVITY"
%token TOK_VACUUM_PERMEABILITY "VACUUM_PERMEABILITY"
%token TOK_AVOGADRO_CONSTANT "AVOGADRO_CONSTANT"
%token <ival> TOK_INT_LIT "integer literal"
%token <fval> TOK_REAL_LIT "real literal"
%token <sval> TOK_STRING_LIT "string literal"
%token <sval> TOK_IDENTIFIER "identifier"
%token TOK_PLUS "+" TOK_MINUS "-" TOK_STAR "*" TOK_SLASH "/" TOK_PERCENT "%"
%token TOK_CARET "^" TOK_AT "@"
%token TOK_EQ "==" TOK_NEQ "!=" TOK_LT "<" TOK_GT ">" TOK_LEQ "<=" TOK_GEQ ">="
%token TOK_AND "&&" TOK_OR "||" TOK_NOT "!"
%token TOK_ASSIGN "=" TOK_PLUS_ASSIGN "+=" TOK_MINUS_ASSIGN "-="
%token TOK_STAR_ASSIGN "*=" TOK_SLASH_ASSIGN "/="
%token TOK_LPAREN "(" TOK_RPAREN ")" TOK_LBRACKET "[" TOK_RBRACKET "]"
%token TOK_LBRACE "{" TOK_RBRACE "}" TOK_SEMICOLON ";" TOK_COMMA "," TOK_COLON ":"

%nonassoc LOWER_THAN_ELSE
%nonassoc TOK_ELSE

%left  TOK_OR
%left  TOK_AND
%left  TOK_EQ TOK_NEQ
%left  TOK_LT TOK_GT TOK_LEQ TOK_GEQ
%left  TOK_PLUS TOK_MINUS
%left  TOK_STAR TOK_SLASH TOK_PERCENT
%right UMINUS               
%right TOK_CARET           
%left  TOK_AT              

%type <node> program item_list item

%type <node> expr postfix primary constant arg_list
%type <node> init_list init_items init_item
%type <node> unit unit_expr unit_term unit_atom
%type <sval> math_func
%type <ival> int_exponent

%start program

%%

program
    : item_list
        { ast_root = $1; $$ = NULL; /* ownership moved to ast_root */ }
    ;


item_list
    : %empty
        { $$ = lst(NK_PROGRAM, "Program", 1, 1); }
    | item_list item
        { $$ = lst_add($1, $2); }
    ;

item
    : error TOK_SEMICOLON
        { yyerrok; $$ = nd(NK_ERROR, "Error", ND_LOC(@1)); }
    | error TOK_RBRACE
        { yyerrok; $$ = nd(NK_ERROR, "Error", ND_LOC(@1)); }
    | expr TOK_SEMICOLON      { $$ = $1; }
    | init_list TOK_SEMICOLON { $$ = $1; }
    ;

expr
    : expr TOK_OR  expr   { $$ = ex_binop("||", ND_LOC(@2), $1, $3); }
    | expr TOK_AND expr   { $$ = ex_binop("&&", ND_LOC(@2), $1, $3); }
    | expr TOK_EQ  expr   { $$ = ex_binop("==", ND_LOC(@2), $1, $3); }
    | expr TOK_NEQ expr   { $$ = ex_binop("!=", ND_LOC(@2), $1, $3); }
    | expr TOK_LT  expr   { $$ = ex_binop("<",  ND_LOC(@2), $1, $3); }
    | expr TOK_LEQ expr   { $$ = ex_binop("<=", ND_LOC(@2), $1, $3); }
    | expr TOK_GT  expr   { $$ = ex_binop(">",  ND_LOC(@2), $1, $3); }
    | expr TOK_GEQ expr   { $$ = ex_binop(">=", ND_LOC(@2), $1, $3); }
    | expr TOK_PLUS    expr { $$ = ex_binop("+", ND_LOC(@2), $1, $3); }
    | expr TOK_MINUS   expr { $$ = ex_binop("-", ND_LOC(@2), $1, $3); }
    | expr TOK_STAR    expr { $$ = ex_binop("*", ND_LOC(@2), $1, $3); }
    | expr TOK_SLASH   expr { $$ = ex_binop("/", ND_LOC(@2), $1, $3); }
    | expr TOK_PERCENT expr { $$ = ex_binop("%", ND_LOC(@2), $1, $3); }
    | expr TOK_CARET   expr { $$ = ex_binop("^", ND_LOC(@2), $1, $3); }
    | TOK_MINUS expr %prec UMINUS { $$ = ex_unop("-", ND_LOC(@1), $2); }
    | TOK_PLUS  expr %prec UMINUS { $$ = ex_unop("+", ND_LOC(@1), $2); }
    | TOK_NOT   expr %prec UMINUS { $$ = ex_unop("!", ND_LOC(@1), $2); }
    | expr TOK_AT unit    { $$ = nd2(K_ANNOT, "Annot", ND_LOC(@2), $1, $3); }
    | postfix             { $$ = $1; }
    ;

postfix
    : primary                                { $$ = $1; }
    | postfix TOK_LBRACKET expr TOK_RBRACKET { $$ = nd2(K_INDEX, "Index", ND_LOC(@2), $1, $3); }
    ;

primary
    : TOK_INT_LIT  { $$ = nd_int (K_INT_LIT,  "IntLit",  ND_LOC(@1), $1); }
    | TOK_REAL_LIT { $$ = nd_real(K_REAL_LIT, "RealLit", ND_LOC(@1), $1); }
    | TOK_TRUE     { $$ = nd_int (K_BOOL_LIT, "BoolLit", ND_LOC(@1), 1); }
    | TOK_FALSE    { $$ = nd_int (K_BOOL_LIT, "BoolLit", ND_LOC(@1), 0); }
    | constant     { $$ = $1; }
    | TOK_IDENTIFIER { $$ = nd_str(K_IDENT, "Ident", ND_LOC(@1), $1); }
    | TOK_LPAREN expr TOK_RPAREN { $$ = $2; }
    | math_func TOK_LPAREN arg_list TOK_RPAREN
        { $$ = ex_call($1, ND_LOC(@1), $3); }
    | TOK_REAL TOK_LPAREN expr TOK_RPAREN
        { $$ = ex_call(ex_strdup("real"), ND_LOC(@1),
                       lst1(K_ARG_LIST, "ArgList", ND_LOC(@3), $3)); }
    ;

constant
    : TOK_PI                      { $$ = nd_str(K_CONST, "Const", ND_LOC(@1), ex_strdup("PI")); }
    | TOK_EULER_CONSTANT          { $$ = nd_str(K_CONST, "Const", ND_LOC(@1), ex_strdup("EULER_CONSTANT")); }
    | TOK_SQRT_2                  { $$ = nd_str(K_CONST, "Const", ND_LOC(@1), ex_strdup("SQRT_2")); }
    | TOK_PLANCK_CONSTANT         { $$ = nd_str(K_CONST, "Const", ND_LOC(@1), ex_strdup("PLANCK_CONSTANT")); }
    | TOK_REDUCED_PLANCK_CONSTANT { $$ = nd_str(K_CONST, "Const", ND_LOC(@1), ex_strdup("REDUCED_PLANCK_CONSTANT")); }
    | TOK_SPEED_OF_LIGHT          { $$ = nd_str(K_CONST, "Const", ND_LOC(@1), ex_strdup("SPEED_OF_LIGHT")); }
    | TOK_BOLTZMANN_CONSTANT      { $$ = nd_str(K_CONST, "Const", ND_LOC(@1), ex_strdup("BOLTZMANN_CONSTANT")); }
    | TOK_ELEMENTARY_CHARGE       { $$ = nd_str(K_CONST, "Const", ND_LOC(@1), ex_strdup("ELEMENTARY_CHARGE")); }
    | TOK_ELECTRON_MASS           { $$ = nd_str(K_CONST, "Const", ND_LOC(@1), ex_strdup("ELECTRON_MASS")); }
    | TOK_PROTON_MASS             { $$ = nd_str(K_CONST, "Const", ND_LOC(@1), ex_strdup("PROTON_MASS")); }
    | TOK_NEUTRON_MASS            { $$ = nd_str(K_CONST, "Const", ND_LOC(@1), ex_strdup("NEUTRON_MASS")); }
    | TOK_VACUUM_PERMITTIVITY     { $$ = nd_str(K_CONST, "Const", ND_LOC(@1), ex_strdup("VACUUM_PERMITTIVITY")); }
    | TOK_VACUUM_PERMEABILITY     { $$ = nd_str(K_CONST, "Const", ND_LOC(@1), ex_strdup("VACUUM_PERMEABILITY")); }
    | TOK_AVOGADRO_CONSTANT       { $$ = nd_str(K_CONST, "Const", ND_LOC(@1), ex_strdup("AVOGADRO_CONSTANT")); }
    ;

math_func
    : TOK_ABS   { $$ = ex_strdup("abs"); }
    | TOK_MIN   { $$ = ex_strdup("min"); }
    | TOK_MAX   { $$ = ex_strdup("max"); }
    | TOK_FLOOR { $$ = ex_strdup("floor"); }
    | TOK_CEIL  { $$ = ex_strdup("ceil"); }
    | TOK_SQRT  { $$ = ex_strdup("sqrt"); }
    | TOK_POW   { $$ = ex_strdup("pow"); }
    | TOK_EXP   { $$ = ex_strdup("exp"); }
    | TOK_LOG   { $$ = ex_strdup("log"); }
    | TOK_LOG10 { $$ = ex_strdup("log10"); }
    | TOK_SIN   { $$ = ex_strdup("sin"); }
    | TOK_COS   { $$ = ex_strdup("cos"); }
    | TOK_TAN   { $$ = ex_strdup("tan"); }
    | TOK_ASIN  { $$ = ex_strdup("asin"); }
    | TOK_ACOS  { $$ = ex_strdup("acos"); }
    | TOK_ATAN  { $$ = ex_strdup("atan"); }
    | TOK_ATAN2 { $$ = ex_strdup("atan2"); }
    | TOK_SINH  { $$ = ex_strdup("sinh"); }
    | TOK_COSH  { $$ = ex_strdup("cosh"); }
    | TOK_TANH  { $$ = ex_strdup("tanh"); }
    | TOK_IMAG  { $$ = ex_strdup("imag"); }
    | TOK_ARG   { $$ = ex_strdup("arg"); }
    | TOK_CONJ  { $$ = ex_strdup("conj"); }
    ;

arg_list
    : expr                      { $$ = lst1(K_ARG_LIST, "ArgList", ND_LOC(@1), $1); }
    | arg_list TOK_COMMA expr   { $$ = lst_add($1, $3); }
    ;

init_list
    : TOK_LBRACE init_items TOK_RBRACE
        { $$ = $2;                           
          $$->line = @1.first_line;
          $$->column = @1.first_column; }
    ;

init_items
    : init_item                       { $$ = lst1(K_INIT_LIST, "InitList", ND_LOC(@1), $1); }
    | init_items TOK_COMMA init_item  { $$ = lst_add($1, $3); }
    ;

init_item
    : expr        { $$ = $1; }
    | init_list   { $$ = $1; }
    ;

unit
    : TOK_LPAREN unit_expr TOK_RPAREN
        { $$ = nd1(K_UNIT, "Unit", ND_LOC(@1), $2); }
    ;

unit_expr
    : unit_term                        { $$ = $1; }
    | unit_expr TOK_STAR  unit_term    { $$ = nd2(K_UNIT_MUL, "UnitMul", ND_LOC(@2), $1, $3); }
    | unit_expr TOK_SLASH unit_term    { $$ = nd2(K_UNIT_DIV, "UnitDiv", ND_LOC(@2), $1, $3); }
    ;

unit_term
    : unit_atom                          { $$ = $1; }
    | unit_atom TOK_CARET int_exponent   { $$ = ex_set_int(
                                               nd1(K_UNIT_POW, "UnitPow", ND_LOC(@2), $1), $3); }
    ;

unit_atom
    : TOK_IDENTIFIER { $$ = nd_str(K_UNIT_NAME, "UnitName", ND_LOC(@1), $1); }
    | TOK_INT_LIT    { if ($1 != 1) {
                           yyerror("only the literal 1 is allowed in a unit");
                           YYERROR;
                       }
                       $$ = nd(K_UNIT_ONE, "UnitOne", ND_LOC(@1)); }
    ;

int_exponent
    : TOK_INT_LIT                { $$ = $1; }
    | TOK_MINUS TOK_INT_LIT      { $$ = -$2; }
    ;

%%

void yyerror(const char *msg) {
    const char *rest = msg;
    if (strncmp(msg, "syntax error, ", 14) == 0) {
        rest = msg + 14;
        fprintf(stderr, "%s:%d:%d: syntax error: %s\n", g_filename,
                yylloc.first_line, yylloc.first_column, rest);
    } else if (strcmp(msg, "syntax error") == 0) {
        fprintf(stderr, "%s:%d:%d: syntax error\n", g_filename,
                yylloc.first_line, yylloc.first_column);
    } else {
        fprintf(stderr, "%s:%d:%d: error: %s\n", g_filename,
                yylloc.first_line, yylloc.first_column, msg);
    }
    error_count++;
}
