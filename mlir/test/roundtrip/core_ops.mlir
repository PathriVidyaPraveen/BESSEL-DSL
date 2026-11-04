func.func @init_and_observe() -> f64 {
  // initial condition: psi(x) = x
  %psi = bessel.pointwise () : () -> !bessel.field<f64, 1, [101]> {
    %x = bessel.coord 0
    bessel.yield %x : f64
  }
  // square every value
  %sq = bessel.pointwise (%psi) : (!bessel.field<f64, 1, [101]>) -> !bessel.field<f64, 1, [101]> {
  ^bb0(%v: f64):
    %r = arith.mulf %v, %v : f64
    bessel.yield %r : f64
  }
  %total = bessel.integrate %sq {cell_volume = 0.1 : f64} : !bessel.field<f64, 1, [101]> -> f64
  bessel.output %sq {observable = "square"} : !bessel.field<f64, 1, [101]>
  bessel.output %total {observable = "total"} : f64
  return %total : f64
}

func.func @spinor_swap() {
  %f = bessel.alloc : !bessel.field<complex<f64>, 2, [50]>
  // two components in, two components out: swap them
  %g = bessel.pointwise (%f) : (!bessel.field<complex<f64>, 2, [50]>) -> !bessel.field<complex<f64>, 2, [50]> {
  ^bb0(%a: complex<f64>, %b: complex<f64>):
    bessel.yield %b, %a : complex<f64>, complex<f64>
  }
  return
}
