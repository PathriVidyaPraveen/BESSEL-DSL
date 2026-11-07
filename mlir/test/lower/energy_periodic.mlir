module attributes {bessel.hbar = 1.0 : f64, bessel.lo = [-5.0 : f64], bessel.step = [0.1 : f64]} {
  func.func @bessel_main() {
    %V = bessel.pointwise () : () -> !bessel.field<f64, 1, [100]> {
      %x = bessel.coord 0
      %h = arith.constant 0.5 : f64
      %x2 = arith.mulf %x, %x : f64
      %v = arith.mulf %h, %x2 : f64
      bessel.yield %v : f64
    }
    %psi = bessel.pointwise () : () -> !bessel.field<complex<f64>, 1, [100]> {
      %x = bessel.coord 0
      %x2 = arith.mulf %x, %x : f64
      %m = arith.constant -0.5 : f64
      %e = arith.mulf %x2, %m : f64
      %g = math.exp %e : f64
      %z = arith.constant 0.0 : f64
      %v = complex.create %g, %z : complex<f64>
      bessel.yield %v : complex<f64>
    }
    bessel.periodic %psi : !bessel.field<complex<f64>, 1, [100]>
    %mass = arith.constant 1.0 : f64
    %T = bessel.kinetic %mass : f64 -> !bessel.operator<complex<f64>, 1>
    %U = bessel.potential %V : !bessel.field<f64, 1, [100]> -> !bessel.operator<complex<f64>, 1>
    %H = bessel.add %T, %U : !bessel.operator<complex<f64>, 1>, !bessel.operator<complex<f64>, 1> -> !bessel.operator<complex<f64>, 1>
    %E = bessel.expectation %H, %psi {cell_volume = 0.1 : f64} : !bessel.operator<complex<f64>, 1>, !bessel.field<complex<f64>, 1, [100]> -> complex<f64>
    bessel.output %E {observable = "energy"} : complex<f64>
    return
  }
}
