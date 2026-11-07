module attributes {bessel.hbar = 1.0 : f64, bessel.lo = [0.0 : f64, 0.0 : f64], bessel.step = [0.5 : f64, 0.25 : f64]} {
  func.func @bessel_main() {
    %f = bessel.pointwise () : () -> !bessel.field<complex<f64>, 2, [8, 6]> {
      %x = bessel.coord 0
      %y = bessel.coord 1
      %zero = arith.constant 0.0 : f64
      %a = complex.create %x, %zero : complex<f64>
      %b = complex.create %y, %zero : complex<f64>
      bessel.yield %a, %b : complex<f64>, complex<f64>
    }
    %dens = bessel.pointwise (%f) : (!bessel.field<complex<f64>, 2, [8, 6]>) -> !bessel.field<f64, 1, [8, 6]> {
    ^bb0(%p: complex<f64>, %q: complex<f64>):
      %pa = complex.abs %p : complex<f64>
      %qa = complex.abs %q : complex<f64>
      %p2 = arith.mulf %pa, %pa : f64
      %q2 = arith.mulf %qa, %qa : f64
      %s = arith.addf %p2, %q2 : f64
      bessel.yield %s : f64
    }
    bessel.output %dens {observable = "density"} : !bessel.field<f64, 1, [8, 6]>
    return
  }
}
