%{
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <errno.h> 

int line_num = 1;
int col_num = 1;
int error_count = 0;

#define UPD_COL() (col_num += yyleng)

char string_buf[4096];
int string_pos;
int string_col; 
int string_overflow; 

//append one char to string_buf,is string is long and exceeds max size, give error. 
#define STR_PUT(c) do {                                                     
		if (string_pos <(int)sizeof(string_buf) - 1) {                     
			string_buf[string_pos++] =(c);                                 
		} else if(!string_overflow) {                                      
			fprintf(stderr, "Lexical error at line %d, col %d: string literal too long (max %d characters)\n",line_num, string_col, (int)sizeof(string_buf)- 1);     
			error_count++;                                                  
			string_overflow = 1;                                            
		}                                                                   
	}while(0)

// include parser header when connecting lexer to bison

// #include "bessel_parser.tab.h"


//token types- we are starting from 256 to avoid any clashes with ASCII char codes.
//in parser mode we should comment this enum

enum TokenType {
	//type keywords 
	TOK_INT = 256,TOK_REAL,TOK_COMPLEX,TOK_BOOL,
	//declaration keywords 
	TOK_FIELD,TOK_DOMAIN,TOK_STEP,TOK_EQUATION,TOK_INITIAL,TOK_BOUNDARY,TOK_EVOLVE,TOK_OPERATOR,TOK_OBSERVABLE,TOK_SYMMETRY,
	// equation classes 
	TOK_TDSE,TOK_TISE,TOK_GPE,
	// control flow 
	TOK_IF,TOK_ELSE,TOK_FOR,TOK_WHILE,TOK_DO,TOK_RETURN,
	// boundary types 
	TOK_PERIODIC,TOK_DIRICHLET,TOK_ABSORBING,
	// Evolve parameters 
	TOK_FROM,TOK_TO,
	// built-in physics operators 
	TOK_KINETIC,TOK_POTENTIAL,TOK_MOMENTUM,TOK_POSITION,
	TOK_SIGMA_X,TOK_SIGMA_Y,TOK_SIGMA_Z,
	TOK_LAPLACIAN,TOK_GRADIENT,TOK_DDT,TOK_INTEGRATE,TOK_COMMUTATOR,TOK_EXPECTATION,
	// Symmetry labels 
	TOK_EVEN,TOK_ODD,
	// boolean literals 
	TOK_TRUE,TOK_FALSE,
	// predefined math functions 
	TOK_ABS,TOK_MIN,TOK_MAX,TOK_FLOOR,TOK_CEIL,TOK_SQRT,TOK_POW,TOK_EXP,TOK_LOG,TOK_LOG10,
	TOK_SIN,TOK_COS,TOK_TAN,TOK_ASIN,TOK_ACOS,TOK_ATAN,TOK_ATAN2,TOK_SINH,TOK_COSH,TOK_TANH,
	TOK_IMAG,TOK_ARG,TOK_CONJ,
	// input output
	TOK_PRINT,
	// physical constants 
	TOK_PI,
	TOK_EULER_CONSTANT,
	TOK_SQRT_2,
	TOK_PLANCK_CONSTANT,
	TOK_REDUCED_PLANCK_CONSTANT,
	TOK_SPEED_OF_LIGHT,
	TOK_BOLTZMANN_CONSTANT,
	TOK_ELEMENTARY_CHARGE,
	TOK_ELECTRON_MASS,
	TOK_PROTON_MASS,
	TOK_NEUTRON_MASS,
	TOK_VACUUM_PERMITTIVITY,
	TOK_VACUUM_PERMEABILITY,
	TOK_AVOGADRO_CONSTANT,
	// literals 
	TOK_INT_LIT,
	TOK_REAL_LIT,
	TOK_STRING_LIT,
	// identifier 
	TOK_IDENTIFIER,
	// arithmetic operators 
	TOK_PLUS,TOK_MINUS,TOK_STAR,TOK_SLASH,TOK_PERCENT,TOK_CARET,
	// relational operators 
	TOK_EQ,TOK_NEQ,TOK_LT,TOK_GT,TOK_LEQ,TOK_GEQ,
	// logical operators 
	TOK_AND,TOK_OR,TOK_NOT,
	// assignment operators 
	TOK_ASSIGN,TOK_PLUS_ASSIGN,TOK_MINUS_ASSIGN,TOK_STAR_ASSIGN,TOK_SLASH_ASSIGN,
	// delimiters
	TOK_LPAREN,TOK_RPAREN,TOK_LBRACKET,TOK_RBRACKET,TOK_LBRACE,TOK_RBRACE,TOK_SEMICOLON,TOK_COMMA,TOK_COLON,
	// special 
	TOK_EOF_TOKEN,TOK_UNKNOWN
};

// semantic value carried to parser. comment this in parser node. YYSTYPE in bessel_parsel.tab.h
// %union in parser must have same ival/fval/sval members

typedef union {
	int64_t ival;
	double fval;
	char *sval;
}YYSTYPE;
YYSTYPE yylval;































































































































































































/* in parser mode just replace the below macro with the given line - 
      #define TOKEN(t)  do { UPD_COL(); return (t); } while (0)
   so that it just returns token to parser without printing them*/
#define TOKEN(t)  do {                                  
		print_token((t), yytext, line_num, col_num);    
		UPD_COL();                                      
		return (t);                                     
	} while (0)
%}

%option noyywrap
%option noinput
%option nounput

%x COMMENT
%x STRING_STATE

DIGIT [0-9]
LETTER [a-zA-Z_]
ID {LETTER}({LETTER}|{DIGIT})*
INT_LIT {DIGIT}+
REAL_A  {DIGIT}+"."{DIGIT}*([eE][+-]?{DIGIT}+)?
REAL_B  "."{DIGIT}+([eE][+-]?{DIGIT}+)?
REAL_C  {DIGIT}+[eE][+-]?{DIGIT}+
NUMBER  ({REAL_A}|{REAL_B}|{REAL_C}|{INT_LIT})
NUMCHAR  ({DIGIT}|{LETTER}|".")
%%

















































































































































































































































int main(int argc, char **argv){
	if (argc < 2) {
		fprintf(stderr, "Usage: %s <input.bessel>\n",argv[0]);
		return 1;
	}
	yyin = fopen(argv[1], "r");
	if (!yyin) {
		fprintf(stderr, "Error: cannot open file '%s'\n",argv[1]);
		return 1;
	}
	printf("Tokenising: %s\n", argv[1]);
	printf("%-9s %-8s %-28s  %s\n", "Line", "Col", "Token", "Lexeme");
	printf("\n");
	while (yylex() != 0);
	printf("Lexical analysis complete.  Lines: %d  Errors: %d\n",line_num, error_count);
	fclose(yyin);
	return (error_count > 0) ? 1 : 0;
}
