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
#include "ast_expr.h" 
#include "ast_decl.h"
#include "ast_stmt.h"
#include "ast_phys.h"
#include "ast_op.h"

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

%type <node> type var_decl var_decl_nosemi func_def
%type <node> param_list param_list_opt param dims_opt init_opt

%type <node> block stmt stmt_list lvalue assign_nosemi assign_stmt
%type <node> call call_stmt if_stmt for_stmt for_init for_cond for_update
%type <node> while_stmt do_while_stmt return_stmt print_stmt print_args print_arg
%type <sval> assign_op

/* physics declarations */
%type <node> domain_decl field_decl initial_decl init_params init_rhs
%type <node> eq_decl boundary_decl bnd_spec abs_args abs_arg evolve_decl
%type <sval> eq_class
%type <node> operator_decl observable_decl symmetry_decl sym_kind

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
    | var_decl                { $$ = $1; }   
    | func_def                { $$ = $1; }
    | domain_decl             { $$ = $1; }   
    | field_decl              { $$ = $1; }   
    | initial_decl            { $$ = $1; }   
    | eq_decl                 { $$ = $1; }   
    | boundary_decl           { $$ = $1; }   
    | evolve_decl             { $$ = $1; }
    | operator_decl           { $$ = $1; }
    | observable_decl         { $$ = $1; }
    | symmetry_decl           { $$ = $1; }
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
    | call        { $$ = $1; }
    | math_func TOK_LPAREN arg_list TOK_RPAREN
        { $$ = ex_call($1, ND_LOC(@1), $3); }
    | math_func TOK_LPAREN TOK_RPAREN
        { $$ = ex_call($1, ND_LOC(@1), lst(K_ARG_LIST, "ArgList", ND_LOC(@2))); }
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
    | TOK_KINETIC     { $$ = ex_strdup("kinetic"); }
    | TOK_POTENTIAL   { $$ = ex_strdup("potential"); }
    | TOK_MOMENTUM    { $$ = ex_strdup("momentum"); }
    | TOK_POSITION    { $$ = ex_strdup("position"); }
    | TOK_LAPLACIAN   { $$ = ex_strdup("laplacian"); }
    | TOK_GRADIENT    { $$ = ex_strdup("gradient"); }
    | TOK_DDT         { $$ = ex_strdup("ddt"); }
    | TOK_COMMUTATOR  { $$ = ex_strdup("commutator"); }
    | TOK_EXPECTATION { $$ = ex_strdup("expectation"); }
    | TOK_INTEGRATE   { $$ = ex_strdup("integrate"); }
    ;

call
    : TOK_IDENTIFIER TOK_LPAREN TOK_RPAREN
        { $$ = ex_call($1, ND_LOC(@1), lst(K_ARG_LIST, "ArgList", ND_LOC(@2))); }
    | TOK_IDENTIFIER TOK_LPAREN arg_list TOK_RPAREN
        { $$ = ex_call($1, ND_LOC(@1), $3); }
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

//basic types supported by BESSEL => create Type node
type :
    TOK_INT       {$$ = dc_type("int", ND_LOC(@1));}
    | TOK_REAL    {$$ = dc_type("real", ND_LOC(@1));}
    | TOK_COMPLEX {$$ = dc_type("complex", ND_LOC(@1));}
    | TOK_BOOL    {$$ = dc_type("bool", ND_LOC(@1));}
    ;

//normal var decl's semicolon handled here
var_decl:
    var_decl_nosemi TOK_SEMICOLON {$$ = $1;}
    ;

//type + name + optional array dims + optional init
var_decl_nosemi:
    type TOK_IDENTIFIER dims_opt init_opt {$$ = dc_var_decl($2, ND_LOC(@1), $1, $3, $4);}
    ;

//array dims: empty for scalar, multiple [] for arrays
dims_opt:
    %empty                                    {$$ = lst(K_DIM_LIST, "DimList", ND_LOC(@$));}
    | dims_opt TOK_LBRACKET expr TOK_RBRACKET {$$ = lst_add($1, $3);}
    ;

//init is optional, supports both expr and init_list
init_opt:
    %empty                    {$$ = dc_empty(ND_LOC(@$));}
    | TOK_ASSIGN expr         {$$ = $2;}
    | TOK_ASSIGN init_list    {$$ = $2;}
    ;

//function: return type, name, params and body
func_def:
    type TOK_IDENTIFIER TOK_LPAREN param_list_opt TOK_RPAREN block {$$ = dc_func_def($2, ND_LOC(@1), $1, $4, $6);}
    ;

//empty params also allowed
param_list_opt:
    %empty       {$$ = lst(K_PARAM_LIST, "ParamList", ND_LOC(@$));}
    | param_list {$$ = $1;}
    ;

//comma-separated params: so that we can add any params to the list
param_list:
    param                         {$$ = lst1(K_PARAM_LIST, "ParamList", ND_LOC(@1), $1);}
    | param_list TOK_COMMA param  {$$ = lst_add($1, $3);}
    ;

//param = type + name + optional array dims
param:
    type TOK_IDENTIFIER dims_opt {$$ = dc_param($2, ND_LOC(@1), $1, $3);}
    ;

/* physics declarations */

// domain x = [low, high] step s;
domain_decl:
    TOK_DOMAIN TOK_IDENTIFIER TOK_ASSIGN
    TOK_LBRACKET expr TOK_COMMA expr TOK_RBRACKET
    TOK_STEP expr TOK_SEMICOLON
        {$$ = ph_domain($2, ND_LOC(@1), $5, $7, $10);}
    ;

// field psi : type;   or   field chi : complex[2];
field_decl:
    TOK_FIELD TOK_IDENTIFIER TOK_COLON type dims_opt TOK_SEMICOLON
        {$$ = ph_field($2, ND_LOC(@1), $4, $5);}
    ;

// initial psi(x, y) = expr;   or   initial chi(x) = {..., 0.0};
initial_decl:
    TOK_INITIAL TOK_IDENTIFIER TOK_LPAREN init_params TOK_RPAREN
    TOK_ASSIGN init_rhs TOK_SEMICOLON
        {$$ = ph_initial($2, ND_LOC(@1), $4, $7);}
    ;

// coordinates like x or x, y 
init_params:
    TOK_IDENTIFIER
        {$$ = lst1(K_INIT_PLIST, "InitParams", ND_LOC(@1),
                   ph_init_param($1, ND_LOC(@1)));}
    | init_params TOK_COMMA TOK_IDENTIFIER
        {$$ = lst_add($1, ph_init_param($3, ND_LOC(@3)));}
    ;

// initial value is an expression or a list 
init_rhs:
    expr        {$$ = $1;}
    | init_list {$$ = $1;}
    ;

// equation TDSE { L = R; }   - the '=' here is a plain assignment 
eq_decl:
    TOK_EQUATION eq_class TOK_LBRACE
    expr TOK_ASSIGN expr TOK_SEMICOLON
    TOK_RBRACE
        {$$ = ph_eq($2, ND_LOC(@1), $4, $6);}
    ;

// equation class keywords, carried as a heap string
eq_class:
    TOK_TDSE {$$ = ex_strdup("TDSE");}
    | TOK_TISE {$$ = ex_strdup("TISE");}
    | TOK_GPE  {$$ = ex_strdup("GPE");}
    ;

// boundary psi { spec }
boundary_decl:
    TOK_BOUNDARY TOK_IDENTIFIER TOK_LBRACE bnd_spec TOK_RBRACE
        {$$ = ph_boundary($2, ND_LOC(@1), $4);}
    ;

bnd_spec:
    TOK_PERIODIC TOK_SEMICOLON
        {$$ = nd(K_BND_PERIODIC, "BndPeriodic", ND_LOC(@1));}
    | TOK_DIRICHLET TOK_LPAREN expr TOK_RPAREN TOK_SEMICOLON
        {$$ = nd1(K_BND_DIRICHLET, "BndDirichlet", ND_LOC(@1), $3);}
    | TOK_ABSORBING TOK_LPAREN abs_args TOK_RPAREN TOK_SEMICOLON
        {$$ = $3;
         $$->line = @1.first_line; $$->column = @1.first_column;}
    ;

// one or more key=value pairs inside absorbing(...)
abs_args:
    abs_arg
        {$$ = lst1(K_BND_ABSORB, "BndAbsorb", ND_LOC(@1), $1);}
    | abs_args TOK_COMMA abs_arg
        {$$ = lst_add($1, $3);}
    ;

// width = 10.0    strength = 0.05
abs_arg:
    TOK_IDENTIFIER TOK_ASSIGN expr
        {$$ = ph_abs_arg($1, ND_LOC(@1), $3);}
    ;

// evolve psi { from a; to b; step s; }   
evolve_decl:
    TOK_EVOLVE TOK_IDENTIFIER TOK_LBRACE
    TOK_FROM expr TOK_SEMICOLON
    TOK_TO   expr TOK_SEMICOLON
    TOK_STEP expr TOK_SEMICOLON
    TOK_RBRACE
        {$$ = ph_evolve($2, ND_LOC(@1), $5, $8, $11);}
    ;

// operator H = kinetic(mass) + potential(V);
operator_decl:
    TOK_OPERATOR TOK_IDENTIFIER TOK_ASSIGN expr TOK_SEMICOLON
        {$$ = op_operator($2, ND_LOC(@1), $4);}
    ;

// observable energy = expectation(H,psi);
observable_decl:
    TOK_OBSERVABLE TOK_IDENTIFIER TOK_ASSIGN expr TOK_SEMICOLON
        {$$ = op_observable($2, ND_LOC(@1), $4);}
    ;

// symmetry V : even;
symmetry_decl:
    TOK_SYMMETRY TOK_IDENTIFIER TOK_COLON sym_kind TOK_SEMICOLON
        {$$ = op_symmetry($2, ND_LOC(@1), $4);}
    ;

sym_kind:
    TOK_EVEN {$$ = nd_str(K_SYM_KIND,"SymKind",ND_LOC(@1),ex_strdup("even"));}
    | TOK_ODD {$$ = nd_str(K_SYM_KIND,"SymKind",ND_LOC(@1),ex_strdup("odd"));}
    ;


//block contains stmt_list => update location to opening '{'
block:
    TOK_LBRACE stmt_list TOK_RBRACE
        {$$ = $2;
         $$->line = @1.first_line; $$->column = @1.first_column;}
    ;

//empty block allowed; otherwise add each stmt to the list
stmt_list:
    %empty            {$$ = lst(K_BLOCK, "Block", ND_LOC(@$));}
    | stmt_list stmt  {$$ = lst_add($1, $2);}
    ;

//all supported stmt types => declarations, assignments, loops, etc
stmt:
    block           {$$ = $1;}
    | var_decl      {$$ = $1;}
    | assign_stmt   {$$ = $1;}
    | call_stmt     {$$ = $1;}
    | if_stmt       {$$ = $1;}
    | for_stmt      {$$ = $1;}
    | while_stmt    {$$ = $1;}
    | do_while_stmt {$$ = $1;}
    | return_stmt   {$$ = $1;}
    | print_stmt    {$$ = $1;}
    | error TOK_SEMICOLON { yyerrok; $$ = nd(NK_ERROR,"Error",ND_LOC(@1));}
    ;

//lvalue => identifier or array access, eg. a[i][j]
lvalue:
    TOK_IDENTIFIER                          {$$ = nd_str(K_IDENT, "Ident", ND_LOC(@1), $1);}
    | lvalue TOK_LBRACKET expr TOK_RBRACKET {$$ = nd2(K_INDEX, "Index", ND_LOC(@2), $1, $3);}
    ;

//supported assignment operators
assign_op:
    TOK_ASSIGN         {$$ = ex_strdup("=");}
    | TOK_PLUS_ASSIGN  {$$ = ex_strdup("+=");}
    | TOK_MINUS_ASSIGN {$$ = ex_strdup("-=");}
    | TOK_STAR_ASSIGN  {$$ = ex_strdup("*=");}
    | TOK_SLASH_ASSIGN {$$ = ex_strdup("/=");}
    ;

//assignment w/o ';' => reused in for init and update
assign_nosemi:
    lvalue assign_op expr {$$ = st_assign($2, ND_LOC(@2), $1, $3);}
    ;

//normal assignment => add semicolon
assign_stmt:
    assign_nosemi TOK_SEMICOLON {$$ = $1;}
    ;

//function call used as a stmt => requires ';'
call_stmt:
    call TOK_SEMICOLON {$$ = nd1(K_CALL_STMT, "CallStmt", ND_LOC(@1), $1);}
    ;

//if/else => LOWER_THAN_ELSE resolves dangling else to nearest if 
if_stmt:
    TOK_IF TOK_LPAREN expr TOK_RPAREN stmt %prec LOWER_THAN_ELSE
        {$$ = st_if(ND_LOC(@1), $3, $5, dc_empty(ND_LOC(@5)));}
    | TOK_IF TOK_LPAREN expr TOK_RPAREN stmt TOK_ELSE stmt
        {$$ = st_if(ND_LOC(@1), $3, $5, $7);}
    ;

//for loop => init ; condition ; update, followed by body
for_stmt:
    TOK_FOR TOK_LPAREN for_init TOK_SEMICOLON for_cond TOK_SEMICOLON for_update TOK_RPAREN stmt
        {$$ = st_for(ND_LOC(@1), $3, $5, $7, $9);}
    ;

//for init => empty, var decl or assignment; ';' handled above
for_init:
    %empty            {$$ = dc_empty(ND_LOC(@$));}
    | var_decl_nosemi {$$ = $1;}
    | assign_nosemi   {$$ = $1;}
    ;

//for condition => expr or empty
for_cond:
    %empty   {$$ = dc_empty(ND_LOC(@$));}
    | expr   {$$ = $1;}
    ;

//for update => assignment or empty; no semicolon here
for_update:
    %empty          {$$ = dc_empty(ND_LOC(@$));}
    | assign_nosemi {$$ = $1;}
    ;

//while => check condition first, then execute body
while_stmt:
    TOK_WHILE TOK_LPAREN expr TOK_RPAREN stmt
        {$$ = nd2(K_WHILE, "While", ND_LOC(@1), $3, $5);}
    ;

//do-while => execute body first, then check condition 
do_while_stmt:
    TOK_DO stmt TOK_WHILE TOK_LPAREN expr TOK_RPAREN TOK_SEMICOLON
        {$$ = nd2(K_DO_WHILE, "DoWhile", ND_LOC(@1), $2, $5);}
    ;

//return can have an expr or be empty
return_stmt:
    TOK_RETURN TOK_SEMICOLON
        {$$ = nd1(K_RETURN, "Return", ND_LOC(@1), dc_empty(ND_LOC(@2)));}
    | TOK_RETURN expr TOK_SEMICOLON
        {$$ = nd1(K_RETURN, "Return", ND_LOC(@1), $2);}
    ;

//print stmt => set location to the 'print' keyword
print_stmt:
    TOK_PRINT TOK_LPAREN print_args TOK_RPAREN TOK_SEMICOLON
        {$$ = $3;
         $$->line = @1.first_line; $$->column = @1.first_column;}
    ;

//print args => comma-separated list
print_args:
    print_arg                         {$$ = lst1(K_PRINT, "Print", ND_LOC(@1), $1);}
    | print_args TOK_COMMA print_arg  {$$ = lst_add($1, $3);}
    ;

//print accepts string literals or normal expressions
print_arg:
    TOK_STRING_LIT   {$$ = nd_str(K_STRING_LIT, "StringLit", ND_LOC(@1), $1);}
    | expr           {$$ = $1;}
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
