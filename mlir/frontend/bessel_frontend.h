#ifndef BESSEL_FRONTEND_H
#define BESSEL_FRONTEND_H

#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

//stores the parsed AST and semantic analysis result
//only one frontend can be open at a time because the old C code uses global variables
typedef struct BesselFrontend BesselFrontend;

//parses the file and performs semantic analysis
//status: 0 = success, 1 = file or syntax error, 3 = semantic error
//returns NULL if an error occurs
BesselFrontend *bessel_frontend_open(const char *path, int *status);

//prints the same output as `build/bessel --emit-stencil`.
void bessel_frontend_print_stencil(const BesselFrontend *fe, FILE *out);
void bessel_frontend_close(BesselFrontend *fe);

#ifdef __cplusplus
}
#endif

#endif
