module attributes {bessel.hbar = 1.0 : f64, bessel.lo = [0.0 : f64], bessel.step = [0.1 : f64]} {
  func.func @bessel_main() {
    %psi = bessel.pointwise () : () -> !bessel.field<f64, 1, [101]> {
      %x = bessel.coord 0
      %c = arith.constant 5.0 : f64
      %d = arith.subf %x, %c : f64
      %sq = arith.mulf %d, %d : f64
      %m = arith.constant -0.5 : f64
      %e = arith.mulf %sq, %m : f64
      %g = math.exp %e : f64
      bessel.yield %g : f64
    }
    bessel.output %psi {observable = "psi0"} : !bessel.field<f64, 1, [101]>
    return
  }
}
