#include <cstdio>
#include "bessel_frontend.h"

int main(int argc, char **argv) {
  if (argc != 2) {
    std::fprintf(stderr, "Usage: %s <input.bessel>\n", argv[0]);
    return 2;
  }
  int status = 0;
  BesselFrontend *fe = bessel_frontend_open(argv[1], &status);
  if (!fe) return status ? status : 1;
  bessel_frontend_print_stencil(fe, stdout);
  bessel_frontend_close(fe);
  return 0;
}
