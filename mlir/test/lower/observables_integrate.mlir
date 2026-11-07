module attributes {bessel.hbar = 1.0 : f64, bessel.lo = [0.0 : f64], bessel.step = [0.1 : f64]} {
  func.func @bessel_main() {
    %psi = bessel.pointwise () : () -> !bessel.field<complex<f64>, 1, [101]> {
      %x = bessel.coord 0
      %c = arith.constant 5.0 : f64
      %d = arith.subf %x, %c : f64
      %sq = arith.mulf %d, %d : f64
      %m = arith.constant -0.5 : f64
      %e = arith.mulf %sq, %m : f64
      %g = math.exp %e : f64
      %z = arith.constant 0.0 : f64
      %v = complex.create %g, %z : complex<f64>
      bessel.yield %v : complex<f64>
    }
    %dens = bessel.pointwise (%psi) : (!bessel.field<complex<f64>, 1, [101]>) -> !bessel.field<f64, 1, [101]> {
    ^bb0(%p: complex<f64>):
      %a = complex.abs %p : complex<f64>
      %a2 = arith.mulf %a, %a : f64
      bessel.yield %a2 : f64
    }
    %tot = bessel.integrate %dens {cell_volume = 0.1 : f64} : !bessel.field<f64, 1, [101]> -> f64
    bessel.output %dens {observable = "probability_density"} : !bessel.field<f64, 1, [101]>
    bessel.output %tot {observable = "total_probability"} : f64
    return
  }
}
