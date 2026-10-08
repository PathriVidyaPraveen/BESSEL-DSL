







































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
