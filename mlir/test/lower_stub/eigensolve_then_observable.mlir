// Run with: --lower-bessel-to-affine=stub-solvers=true
// Structural test only: eigensolve is replaced by "eigenstate = input" (no physics).
module attributes {bessel.hbar = 1.0 : f64, bessel.lo = [-10.0 : f64], bessel.step = [0.1 : f64]} {
  func.func @bessel_main() {
    %psi = bessel.alloc : !bessel.field<complex<f64>, 1, [201]>
    bessel.dirichlet %psi {value = 0.0 : f64} : !bessel.field<complex<f64>, 1, [201]>
    %mass = arith.constant 1.0 : f64
    %T = bessel.kinetic %mass : f64 -> !bessel.operator<complex<f64>, 1>
    %es, %E = bessel.eigensolve %T, %psi {equation = "TISE", stencil = {equation = "TISE"}} : !bessel.operator<complex<f64>, 1>, !bessel.field<complex<f64>, 1, [201]> -> !bessel.field<complex<f64>, 1, [201]>, f64
    %r = bessel.expectation %T, %es {cell_volume = 0.1 : f64} : !bessel.operator<complex<f64>, 1>, !bessel.field<complex<f64>, 1, [201]> -> complex<f64>
    bessel.output %r {observable = "energy"} : complex<f64>
    return
  }
}
