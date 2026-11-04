// only checks that the old C headers compile as C++.
extern "C" {
#include "ast.h"
#include "sema.h"
#include "stencil.h"
}
int bessel_header_check_dummy() { return 0; }
