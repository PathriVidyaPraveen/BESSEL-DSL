%{
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <errno.h> 

 #include "bessel_parser.tab.h"

int line_num = 1;
int col_num = 1;
int error_count = 0;

#define UPD_COL() (col_num += yyleng)

char string_buf[4096];
int string_pos;
int string_col; 
int string_overflow; 

//append one char to string_buf,is string is long and exceeds max size, give error. 
#define STR_PUT(c) do {               \                                      
		if (string_pos <(int)sizeof(string_buf) - 1) {                 \    
			string_buf[string_pos++] =(c);                              \   
		} else if(!string_overflow) {                                     \ 
			fprintf(stderr, "Lexical error at line %d, col %d: string literal too long (max %d characters)\n",line_num, string_col, (int)sizeof(string_buf)- 1);     \
			error_count++;                            \                      
			string_overflow = 1;                       \                     
		}                                              \                     
	}while(0)






//token types- we are starting from 256 to avoid any clashes with ASCII char codes.
//in parser mode we should comment this enum


// enum TokenType {
// 	//type keywords 
// 	TOK_INT = 256,TOK_REAL,TOK_COMPLEX,TOK_BOOL,
// 	//declaration keywords 
// 	TOK_FIELD,TOK_DOMAIN,TOK_STEP,TOK_EQUATION,TOK_INITIAL,TOK_BOUNDARY,TOK_EVOLVE,TOK_OPERATOR,TOK_OBSERVABLE,TOK_SYMMETRY,
// 	// equation classes 
// 	TOK_TDSE,TOK_TISE,TOK_GPE,
// 	// control flow 
// 	TOK_IF,TOK_ELSE,TOK_FOR,TOK_WHILE,TOK_DO,TOK_RETURN,
// 	// boundary types 
// 	TOK_PERIODIC,TOK_DIRICHLET,TOK_ABSORBING,
// 	// Evolve parameters 
// 	TOK_FROM,TOK_TO,
// 	// built-in physics operators 
// 	TOK_KINETIC,TOK_POTENTIAL,TOK_MOMENTUM,TOK_POSITION,
// 	TOK_SIGMA_X,TOK_SIGMA_Y,TOK_SIGMA_Z,
// 	TOK_LAPLACIAN,TOK_GRADIENT,TOK_DDT,TOK_INTEGRATE,TOK_COMMUTATOR,TOK_EXPECTATION,
// 	// Symmetry labels 
// 	TOK_EVEN,TOK_ODD,
// 	// boolean literals 
// 	TOK_TRUE,TOK_FALSE,
// 	// predefined math functions 
// 	TOK_ABS,TOK_MIN,TOK_MAX,TOK_FLOOR,TOK_CEIL,TOK_SQRT,TOK_POW,TOK_EXP,TOK_LOG,TOK_LOG10,
// 	TOK_SIN,TOK_COS,TOK_TAN,TOK_ASIN,TOK_ACOS,TOK_ATAN,TOK_ATAN2,TOK_SINH,TOK_COSH,TOK_TANH,
// 	TOK_IMAG,TOK_ARG,TOK_CONJ,
// 	// input output
// 	TOK_PRINT,
// 	// physical constants 
// 	TOK_PI,
// 	TOK_EULER_CONSTANT,
// 	TOK_SQRT_2,
// 	TOK_PLANCK_CONSTANT,
// 	TOK_REDUCED_PLANCK_CONSTANT,
// 	TOK_SPEED_OF_LIGHT,
// 	TOK_BOLTZMANN_CONSTANT,
// 	TOK_ELEMENTARY_CHARGE,
// 	TOK_ELECTRON_MASS,
// 	TOK_PROTON_MASS,
// 	TOK_NEUTRON_MASS,
// 	TOK_VACUUM_PERMITTIVITY,
// 	TOK_VACUUM_PERMEABILITY,
// 	TOK_AVOGADRO_CONSTANT,
// 	// literals 
// 	TOK_INT_LIT,
// 	TOK_REAL_LIT,
// 	TOK_STRING_LIT,
// 	// identifier 
// 	TOK_IDENTIFIER,
// 	// arithmetic operators 
// 	TOK_PLUS,TOK_MINUS,TOK_STAR,TOK_SLASH,TOK_PERCENT,TOK_CARET,
// 	// relational operators 
// 	TOK_EQ,TOK_NEQ,TOK_LT,TOK_GT,TOK_LEQ,TOK_GEQ,
// 	// logical operators 
// 	TOK_AND,TOK_OR,TOK_NOT,
// 	// assignment operators 
// 	TOK_ASSIGN,TOK_PLUS_ASSIGN,TOK_MINUS_ASSIGN,TOK_STAR_ASSIGN,TOK_SLASH_ASSIGN,
// 	// delimiters
// 	TOK_LPAREN,TOK_RPAREN,TOK_LBRACKET,TOK_RBRACKET,TOK_LBRACE,TOK_RBRACE,TOK_SEMICOLON,TOK_COMMA,TOK_COLON,
// 	// special 
// 	TOK_EOF_TOKEN,TOK_UNKNOWN
// };

// semantic value carried to parser. comment this in parser node. YYSTYPE in bessel_parsel.tab.h
// %union in parser must have same ival/fval/sval members

typedef union {
	int64_t ival;
	double fval;
	char *sval;
}YYSTYPE;
YYSTYPE yylval;


const char *tok_to_str(int tok) {
	switch (tok) {
		case TOK_INT:   return "K_INT";
		case TOK_REAL:  return "K_REAL";
		case TOK_COMPLEX: return "K_COMPLEX";
		case TOK_BOOL:   return "K_BOOL";

		case TOK_FIELD:   return "K_FIELD";
		case TOK_DOMAIN:  return "K_DOMAIN";
		case TOK_STEP:    return "K_STEP";
		case TOK_EQUATION: return "K_EQUATION";
		case TOK_INITIAL:    return "K_INITIAL";
		case TOK_BOUNDARY: return "K_BOUNDARY";
		case TOK_EVOLVE:   return "K_EVOLVE";
		case TOK_OPERATOR:  return "K_OPERATOR";
		case TOK_OBSERVABLE: return "K_OBSERVABLE";
		case TOK_SYMMETRY:  return "K_SYMMETRY";

		case TOK_TDSE:  return "K_TDSE";
		case TOK_TISE:  return "K_TISE";
		case TOK_GPE:  return "K_GPE";

		case TOK_IF:    return "K_IF";
		case TOK_ELSE:  return "K_ELSE";
		case TOK_FOR:   return "K_FOR";
		case TOK_WHILE:   return "K_WHILE";
		case TOK_DO:     return "K_DO";
		case TOK_RETURN:  return "K_RETURN";

		case TOK_PERIODIC:  return "K_PERIODIC";
		case TOK_DIRICHLET: return "K_DIRICHLET";
		case TOK_ABSORBING: return "K_ABSORBING";

		case TOK_FROM: return "K_FROM";
		case TOK_TO:  return "K_TO";

		case TOK_KINETIC:  return "K_KINETIC";
		case TOK_POTENTIAL:  return "K_POTENTIAL";
		case TOK_MOMENTUM:  return "K_MOMENTUM";
		case TOK_POSITION:  return "K_POSITION";
		case TOK_SIGMA_X: return "K_SIGMA_X";
		case TOK_SIGMA_Y:  return "K_SIGMA_Y";
		case TOK_SIGMA_Z:  return "K_SIGMA_Z";
		case TOK_LAPLACIAN: return "K_LAPLACIAN";
		case TOK_GRADIENT:  return "K_GRADIENT";
		case TOK_DDT:     return "K_DDT";
		case TOK_INTEGRATE:   return "K_INTEGRATE";
		case TOK_COMMUTATOR:  return "K_COMMUTATOR";
		case TOK_EXPECTATION: return "K_EXPECTATION";

		case TOK_EVEN:      return "K_EVEN";
		case TOK_ODD:   return "K_ODD";

		case TOK_TRUE:   return "BOOL_TRUE";
		case TOK_FALSE:  return "BOOL_FALSE";

		//math functions 
		case TOK_ABS:  return "FUNC_ABS";
		case TOK_MIN:  return "FUNC_MIN";
		case TOK_MAX:  return "FUNC_MAX";
		case TOK_FLOOR: return "FUNC_FLOOR";
		case TOK_CEIL: return "FUNC_CEIL";
		case TOK_SQRT: return "FUNC_SQRT";
		case TOK_POW:  return "FUNC_POW";
		case TOK_EXP:  return "FUNC_EXP";
		case TOK_LOG:   return "FUNC_LOG";
		case TOK_LOG10: return "FUNC_LOG10";
		case TOK_SIN:  return "FUNC_SIN";
		case TOK_COS:  return "FUNC_COS";
		case TOK_TAN:  return "FUNC_TAN";
		case TOK_ASIN: return "FUNC_ASIN";
		case TOK_ACOS: return "FUNC_ACOS";
		case TOK_ATAN: return "FUNC_ATAN";
		case TOK_ATAN2: return "FUNC_ATAN2";
		case TOK_SINH:  return "FUNC_SINH";
		case TOK_COSH: return "FUNC_COSH";
		case TOK_TANH: return "FUNC_TANH";
		case TOK_IMAG: return "FUNC_IMAG";
		case TOK_ARG:  return "FUNC_ARG";
		case TOK_CONJ: return "FUNC_CONJ";

		case TOK_PRINT:  return "KW_PRINT";

		// constants 
		case TOK_PI:             return "CONST_PI";
		case TOK_EULER_CONSTANT:   return "CONST_EULER";
		case TOK_SQRT_2:        return "CONST_SQRT_2";
		case TOK_PLANCK_CONSTANT:    return "CONST_PLANCK";
		case TOK_REDUCED_PLANCK_CONSTANT:  return "CONST_HBAR";
		case TOK_SPEED_OF_LIGHT:    return "CONST_C";
		case TOK_BOLTZMANN_CONSTANT:  return "CONST_KB";
		case TOK_ELEMENTARY_CHARGE:  return "CONST_E_CHARGE";
		case TOK_ELECTRON_MASS:   return "CONST_ME";
		case TOK_PROTON_MASS:    return "CONST_MP";
		case TOK_NEUTRON_MASS:   return "CONST_MN";
		case TOK_VACUUM_PERMITTIVITY:  return "CONST_EPS0";
		case TOK_VACUUM_PERMEABILITY: return "CONST_MU0";
		case TOK_AVOGADRO_CONSTANT: return "CONST_NA";

				case TOK_INT_LIT:  return "INT_LIT";
		case TOK_REAL_LIT:   return "REAL_LIT";
		case TOK_STRING_LIT: return "STRING_LIT";

		case TOK_IDENTIFIER: return "IDENTIFIER";

		case TOK_PLUS:  return "OP_PLUS";
		case TOK_MINUS:  return "OP_MINUS";
		case TOK_STAR:   return "OP_STAR";
		case TOK_SLASH:  return "OP_SLASH";
		case TOK_PERCENT: return "OP_PERCENT";
		case TOK_CARET:  return "OP_CARET";

		case TOK_EQ:  return "OP_EQ";
		case TOK_NEQ: return "OP_NEQ";
		case TOK_LT:  return "OP_LT";
		case TOK_GT:  return "OP_GT";
		case TOK_LEQ: return "OP_LEQ";
		case TOK_GEQ: return "OP_GEQ";

		case TOK_AND: return "OP_AND";
		case TOK_OR:   return "OP_OR";
		case TOK_NOT:  return "OP_NOT";

		case TOK_ASSIGN:      return "OP_ASSIGN";
		case TOK_PLUS_ASSIGN:  return "OP_PLUS_ASSIGN";
		case TOK_MINUS_ASSIGN: return "OP_MINUS_ASSIGN";
		case TOK_STAR_ASSIGN:  return "OP_STAR_ASSIGN";
		case TOK_SLASH_ASSIGN: return "OP_SLASH_ASSIGN";

		case TOK_LPAREN:  return "LPAREN";
		case TOK_RPAREN:  return "RPAREN";
		case TOK_LBRACKET: return "LBRACKET";
		case TOK_RBRACKET: return "RBRACKET";
		case TOK_LBRACE:  return "LBRACE";
		case TOK_RBRACE: return "RBRACE";
		case TOK_SEMICOLON: return "SEMICOLON";
		case TOK_COMMA: return "COMMA";
		case TOK_COLON: return "COLON";

		case TOK_EOF_TOKEN: return "EOF";
		case TOK_UNKNOWN:   return "UNKNOWN";
		default:        return "???";
	}
}

void print_token(int tok, const char *lexeme, int line, int col) {
	printf("Line %-4d Col %-4d  %-28s  %s\n", line, col, tok_to_str(tok), lexeme);
}

/* in parser mode just replace the below macro with the given line - 
      #define TOKEN(t)  do { UPD_COL(); return (t); } while (0)
   so that it just returns token to parser without printing them*/
#define TOKEN(t)  do {                                 \ 
		print_token((t), yytext, line_num, col_num);   \ 
		UPD_COL();                                     \ 
		return (t);                                    \ 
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

[ \t]+    { UPD_COL();}
\n       { line_num++; col_num = 1;}
\r      { }

"//".*    { UPD_COL();}

"/*"      { UPD_COL(); BEGIN(COMMENT);}
<COMMENT>"*/"   { UPD_COL(); BEGIN(INITIAL); }
<COMMENT>\n   { line_num++; col_num = 1; }
<COMMENT>.     { UPD_COL(); }
<COMMENT><<EOF>> {
	fprintf(stderr, "Error: unterminated comment at line %d\n", line_num);
	error_count++; 
  BEGIN(INITIAL);
	return 0;
}


\"     { string_col = col_num; UPD_COL(); string_pos = 0; string_overflow = 0; BEGIN(STRING_STATE); }

<STRING_STATE>\" {
	UPD_COL();
	string_buf[string_pos] = '\0';
	yylval.sval = strdup(string_buf);
	BEGIN(INITIAL);
	print_token(TOK_STRING_LIT, string_buf, line_num, string_col);
	return TOK_STRING_LIT;
}

<STRING_STATE>\\n { UPD_COL(); STR_PUT('\n');}
<STRING_STATE>\\t { UPD_COL(); STR_PUT('\t');}
<STRING_STATE>\\\\ { UPD_COL(); STR_PUT('\\');}
<STRING_STATE>\\\"  { UPD_COL(); STR_PUT('"');}
<STRING_STATE>\n {
	fprintf(stderr, "Error: unterminated string at line %d\n", line_num);
	error_count++;
	line_num++; col_num = 1;
	BEGIN(INITIAL);
}
<STRING_STATE><<EOF>> {
	fprintf(stderr, "Error: unterminated string at EOF (line %d)\n", line_num);
	error_count++;
	BEGIN(INITIAL);

	return 0;
}
<STRING_STATE>.     { UPD_COL(); STR_PUT(yytext[0]); }


"int"     { TOKEN(TOK_INT); }
"real"     { TOKEN(TOK_REAL); }
"complex"   { TOKEN(TOK_COMPLEX); }
"bool"    { TOKEN(TOK_BOOL); }

"field"   { TOKEN(TOK_FIELD); }
"domain"   { TOKEN(TOK_DOMAIN); }
"step"    { TOKEN(TOK_STEP); }
"equation"  { TOKEN(TOK_EQUATION); }
"initial" { TOKEN(TOK_INITIAL); }
"boundary"  { TOKEN(TOK_BOUNDARY); }
"evolve"  { TOKEN(TOK_EVOLVE); }
"operator"  { TOKEN(TOK_OPERATOR); }
"observable" { TOKEN(TOK_OBSERVABLE); }
"symmetry"  { TOKEN(TOK_SYMMETRY); }

"TDSE"     { TOKEN(TOK_TDSE); }
"TISE"    { TOKEN(TOK_TISE); }
"GPE"   { TOKEN(TOK_GPE); }

"if"     { TOKEN(TOK_IF); }
"else"   { TOKEN(TOK_ELSE); }
"for"    { TOKEN(TOK_FOR); }
"while"   { TOKEN(TOK_WHILE); }
"do"   { TOKEN(TOK_DO); }
"return"  { TOKEN(TOK_RETURN); }

"periodic"  { TOKEN(TOK_PERIODIC); }
"dirichlet"  { TOKEN(TOK_DIRICHLET); }
"absorbing"  { TOKEN(TOK_ABSORBING); }

"from"   { TOKEN(TOK_FROM); }
"to"  { TOKEN(TOK_TO); }

"kinetic"    { TOKEN(TOK_KINETIC); }
"potential"   { TOKEN(TOK_POTENTIAL); }
"momentum"  { TOKEN(TOK_MOMENTUM); }
"position"  { TOKEN(TOK_POSITION); }
"sigma_x"   { TOKEN(TOK_SIGMA_X); }
"sigma_y"   { TOKEN(TOK_SIGMA_Y); }
"sigma_z"  { TOKEN(TOK_SIGMA_Z); }
"laplacian"  { TOKEN(TOK_LAPLACIAN); }
"gradient"   { TOKEN(TOK_GRADIENT); }
"ddt"    { TOKEN(TOK_DDT); }
"integrate" { TOKEN(TOK_INTEGRATE); }
"commutator" { TOKEN(TOK_COMMUTATOR); }
"expectation" { TOKEN(TOK_EXPECTATION); }

"even"  { TOKEN(TOK_EVEN); }
"odd"   { TOKEN(TOK_ODD); }

"true"  { TOKEN(TOK_TRUE); }
"false"  { TOKEN(TOK_FALSE); }

"abs"   { TOKEN(TOK_ABS); }
"min"   { TOKEN(TOK_MIN); }
"max"   { TOKEN(TOK_MAX); }
"floor"   { TOKEN(TOK_FLOOR); }
"ceil"  { TOKEN(TOK_CEIL); }
"sqrt"   { TOKEN(TOK_SQRT); }
"pow"   { TOKEN(TOK_POW); }
"exp"    { TOKEN(TOK_EXP); }
"log"    { TOKEN(TOK_LOG); }
"log10"    { TOKEN(TOK_LOG10); }
"sin"    { TOKEN(TOK_SIN); }
"cos"    { TOKEN(TOK_COS); }
"tan"   { TOKEN(TOK_TAN); }
"asin"   { TOKEN(TOK_ASIN); }
"acos"   { TOKEN(TOK_ACOS); }
"atan"    { TOKEN(TOK_ATAN); }
"atan2"   { TOKEN(TOK_ATAN2); }
"sinh"    { TOKEN(TOK_SINH); }
"cosh"   { TOKEN(TOK_COSH); }
"tanh"    { TOKEN(TOK_TANH); }
"imag"    { TOKEN(TOK_IMAG); }
"arg"    { TOKEN(TOK_ARG); }
"conj"    { TOKEN(TOK_CONJ); }

"print"         { TOKEN(TOK_PRINT); }

"PI"       { TOKEN(TOK_PI); }
"EULER_CONSTANT"  { TOKEN(TOK_EULER_CONSTANT); }
"SQRT_2"       { TOKEN(TOK_SQRT_2); }
"PLANCK_CONSTANT"  { TOKEN(TOK_PLANCK_CONSTANT); }
"REDUCED_PLANCK_CONSTANT"   { TOKEN(TOK_REDUCED_PLANCK_CONSTANT); }
"SPEED_OF_LIGHT"     { TOKEN(TOK_SPEED_OF_LIGHT); }
"BOLTZMANN_CONSTANT"   { TOKEN(TOK_BOLTZMANN_CONSTANT); }
"ELEMENTARY_CHARGE"   { TOKEN(TOK_ELEMENTARY_CHARGE); }
"ELECTRON_MASS"       { TOKEN(TOK_ELECTRON_MASS); }
"PROTON_MASS"        { TOKEN(TOK_PROTON_MASS); }
"NEUTRON_MASS"      { TOKEN(TOK_NEUTRON_MASS); }
"VACUUM_PERMITTIVITY"    { TOKEN(TOK_VACUUM_PERMITTIVITY); }
"VACUUM_PERMEABILITY"   { TOKEN(TOK_VACUUM_PERMEABILITY); }
"AVOGADRO_CONSTANT"    { TOKEN(TOK_AVOGADRO_CONSTANT); }

{REAL_A} |
{REAL_B} |
{REAL_C} {
	/* strtod is used here and didn't use atof, because only strtod will set
	   errno = ERANGE when the value does not fit in a double and some overflow happens. */
	errno = 0;

	yylval.fval =strtod(yytext, NULL);
	if (errno == ERANGE) {
		fprintf(stderr, "Lexical error at line %d, col %d: "
		                "real literal out of range '%s'\n",
		        line_num, col_num, yytext);
		error_count++;
		UPD_COL();
	} 
	else {
		TOKEN(TOK_REAL_LIT);
	}
}

{INT_LIT} {
	/* strtoll sets errno = ERANGE when the value won't fit in 64 bits */
	errno = 0;
	yylval.ival = strtoll(yytext, NULL, 10);
	if (errno ==ERANGE) {
		fprintf(stderr, "Lexical error at line %d, col %d: "
		                "integer literal out of range '%s'\n",
		        line_num, col_num, yytext);
		error_count++;
		UPD_COL();
	} 
	else {
		TOKEN(TOK_INT_LIT);
	}
}

{NUMBER}[eE][+-] |
{NUMBER}{NUMCHAR}+ {
	/* Malformed number, cases :
	   1. exponent with some sign but no digits after that ex: 1e+, 1e-, 1.2e+, .5e-, this sign is taken into malformed number and it won't give extra + or - token
	   2. a valid number immediately followed by more digits, letters or dots, ex: 12abc, 1e, 1.2e, .5e, 1..2, 1.2.3, 1e+5x, ... 
		this we should keep after the valid number rules because when equal-length match occurs, flex will pick earlier rule, then valid literal will be taken. */
	fprintf(stderr, "Lexical error at line %d, col %d: malformed number '%s'\n",
	        line_num, col_num, yytext);
	error_count++;
	UPD_COL();
}
{ID}	{yylval.sval = strdup(yytext); 
			TOKEN(TOK_IDENTIFIER); }

"=="	{TOKEN(TOK_EQ);}
"!="	{TOKEN(TOK_NEQ);}
"<="	{TOKEN(TOK_LEQ);}
">="	{TOKEN(TOK_GEQ);}
"&&"	{TOKEN(TOK_AND);}
"||"	{TOKEN(TOK_OR);}
"+="	{TOKEN(TOK_PLUS_ASSIGN);}
"-="	{TOKEN(TOK_MINUS_ASSIGN); }
"*="	{TOKEN(TOK_STAR_ASSIGN); }
"/="	{ TOKEN(TOK_SLASH_ASSIGN);}

"+"	{TOKEN(TOK_PLUS); }
"-"	{TOKEN(TOK_MINUS); }
"*"	{TOKEN(TOK_STAR);}
"/"	{TOKEN(TOK_SLASH); }
"%"	{TOKEN(TOK_PERCENT); }
"^"	{TOKEN(TOK_CARET);}
"<"	{TOKEN(TOK_LT); }
">"	{TOKEN(TOK_GT);}
"!"	{TOKEN(TOK_NOT); }
"="	{TOKEN(TOK_ASSIGN);}

"("	{TOKEN(TOK_LPAREN); }
")"	{TOKEN(TOK_RPAREN);}
"["	{TOKEN(TOK_LBRACKET);}
"]"	{TOKEN(TOK_RBRACKET); }
"{"	{TOKEN(TOK_LBRACE);}
"}"	{TOKEN(TOK_RBRACE); }
";"	{TOKEN(TOK_SEMICOLON);}
","	{TOKEN(TOK_COMMA); }
":"	{TOKEN(TOK_COLON);}

.           {
	fprintf(stderr, "Lexical error at line %d, col %d: "
	                "unexpected character '%s' (0x%02X)\n",
	        line_num, col_num, yytext, (unsigned char)yytext[0]);
	error_count++;
	UPD_COL();
}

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
