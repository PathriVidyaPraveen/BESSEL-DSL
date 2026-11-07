module attributes {bessel.hbar = 1.0 : f64, bessel.lo = [0.0 : f64, 0.0 : f64], bessel.step = [0.1 : f64, 0.1 : f64]} {
  func.func @bessel_main() {
    %f = bessel.pointwise () : () -> !bessel.field<f64, 1, [11, 9]> {
      %x = bessel.coord 0
      %y = bessel.coord 1
      %xy = arith.mulf %x, %y : f64
      bessel.yield %xy : f64
    }
    bessel.dirichlet %f {value = 0.0 : f64} : !bessel.field<f64, 1, [11, 9]>
    %lap = bessel.laplacian %f {spacing = [0.1 : f64, 0.1 : f64]} : !bessel.field<f64, 1, [11, 9]> -> !bessel.field<f64, 1, [11, 9]>
    bessel.output %lap {observable = "lap"} : !bessel.field<f64, 1, [11, 9]>
    return
  }
}
