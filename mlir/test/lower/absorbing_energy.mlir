module attributes {bessel.hbar = 1.0 : f64, bessel.lo = [-5.0 : f64], bessel.step = [0.1 : f64]} {
  func.func @bessel_main() {
    %psi = bessel.pointwise () : () -> !bessel.field<complex<f64>, 1, [101]> {
      %x = bessel.coord 0
      %zero = arith.constant 0.0 : f64
      %v = complex.create %x, %zero : complex<f64>
      bessel.yield %v : complex<f64>
    }
    bessel.absorbing %psi {width = 1.0 : f64, strength = 0.5 : f64} : !bessel.field<complex<f64>, 1, [101]>
    %mass = arith.constant 1.0 : f64
    %T = bessel.kinetic %mass : f64 -> !bessel.operator<complex<f64>, 1>
    %E = bessel.expectation %T, %psi {cell_volume = 0.1 : f64} : !bessel.operator<complex<f64>, 1>, !bessel.field<complex<f64>, 1, [101]> -> complex<f64>
    bessel.output %E {observable = "kinetic_energy"} : complex<f64>
    return
  }
}
