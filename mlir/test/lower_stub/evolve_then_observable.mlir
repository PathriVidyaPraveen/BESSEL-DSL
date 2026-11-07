// Run with: --lower-bessel-to-affine=stub-solvers=true
// Structural test only: evolve is replaced by "result = input" (no time stepping).
module attributes {bessel.hbar = 1.0 : f64, bessel.lo = [0.0 : f64], bessel.step = [0.1 : f64]} {
  func.func @bessel_main() {
    %psi = bessel.pointwise () : () -> !bessel.field<complex<f64>, 1, [100]> {
      %x = bessel.coord 0
      %zero = arith.constant 0.0 : f64
      %v = complex.create %x, %zero : complex<f64>
      bessel.yield %v : complex<f64>
    }
    bessel.periodic %psi : !bessel.field<complex<f64>, 1, [100]>
    %next = bessel.evolve %psi {equation = "TDSE", from = 0.0 : f64, to = 1.0 : f64, step = 0.1 : f64, stencil = {axes = "x"}} : !bessel.field<complex<f64>, 1, [100]> -> !bessel.field<complex<f64>, 1, [100]>
    %mass = arith.constant 1.0 : f64
    %T = bessel.kinetic %mass : f64 -> !bessel.operator<complex<f64>, 1>
    %r = bessel.expectation %T, %next {cell_volume = 0.1 : f64} : !bessel.operator<complex<f64>, 1>, !bessel.field<complex<f64>, 1, [100]> -> complex<f64>
    bessel.output %r {observable = "energy_after"} : complex<f64>
    return
  }
}
