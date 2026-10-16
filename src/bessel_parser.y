%code requires {
#include "ast.h"
}

%code provides {
// shared globals / hooks (defined in bessel_lexer.l, main.c and below) 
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

#include "ast.h" // the %{ %} prologue precedes %code requires in the .c file 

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

// Free semantic values the parser throws away during error recovery. 
%destructor { node_free($$); } <node>
%destructor { free($$); }      <sval>


// Tokens.  Names are fixed by the lexer; do not rename.               
// The quoted alias is only used to make syntax-error messages readable. 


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

%token TOK_PLUS "+" TOK_MINUS "-" TOK_STAR "*" TOK_SLASH "/" TOK_PERCENT "%"
%token TOK_CARET "^" TOK_AT "@"

%token TOK_EQ "==" TOK_NEQ "!=" TOK_LT "<" TOK_GT ">" TOK_LEQ "<=" TOK_GEQ ">="
%token TOK_AND "&&" TOK_OR "||" TOK_NOT "!"

%token TOK_ASSIGN "=" TOK_PLUS_ASSIGN "+=" TOK_MINUS_ASSIGN "-="
%token TOK_STAR_ASSIGN "*=" TOK_SLASH_ASSIGN "/="

%token TOK_LPAREN "(" TOK_RPAREN ")" TOK_LBRACKET "[" TOK_RBRACKET "]"
%token TOK_LBRACE "{" TOK_RBRACE "}" TOK_SEMICOLON ";" TOK_COMMA "," TOK_COLON ":"


// THE central precedence table.  
      


// dangling else
%nonassoc LOWER_THAN_ELSE
%nonassoc TOK_ELSE

// expressions                                              
%left  TOK_OR
%left  TOK_AND
%left  TOK_EQ TOK_NEQ
%left  TOK_LT TOK_GT TOK_LEQ TOK_GEQ
%left  TOK_PLUS TOK_MINUS
%left  TOK_STAR TOK_SLASH TOK_PERCENT
%right UMINUS               // unary - + !   (use %prec UMINUS)     
%right TOK_CARET            // right-associative ^, binds tighter than unary minus: -x^2 = -(x^2) 
%left  TOK_AT               // unit annotation  expr @ [unit]  (tightest) 


//  program  item_list  item  ast_root   

%type <node> program item_list item

%start program

%%

program
    : item_list
        { ast_root = $1; $$ = NULL;}
    ;

// Left-recursive list of top-level items.  An empty file gives an empty,  Program node. 

item_list
    : %empty
        { $$ = lst(NK_PROGRAM, "Program", 1, 1); }
    | item_list item
        { $$ = lst_add($1, $2); }
    ;

/* Top-level items: DECLARATIONS ONLY 
 
  PLACEHOLDERS - each person adds their alternatives right here, keeping the
  same shape (`| rule { $$ = <located node>; }`):
 
   Person 3 :  | var_decl            (scalar/array declaration, with ';')
               | func_def
  Person 5 :  | domain_decl | field_decl | initial_decl | equation_decl
              | boundary_decl | evolve_decl
   Person 6 :  | operator_decl | observable_decl | symmetry_decl
 
  Item-level error recovery (Person 1): skip to the next ';' or '}' and go on.
 */
item
    : error TOK_SEMICOLON
        { yyerrok; $$ = nd(NK_ERROR, "Error", ND_LOC(@1)); }
    | error TOK_RBRACE
        { yyerrok; $$ = nd(NK_ERROR, "Error", ND_LOC(@1)); }
    ;

%%

/ Syntax-error reporter: file:line:col: syntax error: <bison message>.
 // Uses the location of the offending lookahead token. 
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

