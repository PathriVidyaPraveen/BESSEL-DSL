module attributes {bessel.hbar = 1.0 : f64, bessel.lo = [0.0 : f64], bessel.step = [0.1 : f64]} {
  func.func @bessel_main() {
    %psi = bessel.pointwise () : () -> !bessel.field<complex<f64>, 1, [100]> {
      %x = bessel.coord 0
      %zero = arith.constant 0.0 : f64
      %v = complex.create %x, %zero : complex<f64>
      bessel.yield %v : complex<f64>
    }
    bessel.periodic %psi : !bessel.field<complex<f64>, 1, [100]>
    %mass = arith.constant 2.0 : f64
    %T = bessel.kinetic %mass : f64 -> !bessel.operator<complex<f64>, 1>
    %P = bessel.momentum 1 : !bessel.operator<complex<f64>, 1>
    %X = bessel.position 1 : !bessel.operator<complex<f64>, 1>
    %C = bessel.commutator %T, %P : !bessel.operator<complex<f64>, 1>, !bessel.operator<complex<f64>, 1> -> !bessel.operator<complex<f64>, 1>
    %half = arith.constant 0.5 : f64
    %S = bessel.scale_left %half, %C : f64, !bessel.operator<complex<f64>, 1> -> !bessel.operator<complex<f64>, 1>
    %XP = bessel.compose %X, %P : !bessel.operator<complex<f64>, 1>, !bessel.operator<complex<f64>, 1> -> !bessel.operator<complex<f64>, 1>
    %a = bessel.expectation %S, %psi {cell_volume = 0.1 : f64} : !bessel.operator<complex<f64>, 1>, !bessel.field<complex<f64>, 1, [100]> -> complex<f64>
    %b = bessel.expectation %XP, %psi {cell_volume = 0.1 : f64} : !bessel.operator<complex<f64>, 1>, !bessel.field<complex<f64>, 1, [100]> -> complex<f64>
    bessel.output %a {observable = "half_comm"} : complex<f64>
    bessel.output %b {observable = "xp"} : complex<f64>
    return
  }
}
