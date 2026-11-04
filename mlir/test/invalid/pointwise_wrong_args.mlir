func.func @bad() {
  %f = bessel.alloc : !bessel.field<f64, 1, [10]>
  %g = bessel.pointwise (%f) : (!bessel.field<f64, 1, [10]>) -> !bessel.field<f64, 1, [10]> {
    %c = arith.constant 1.0 : f64
    bessel.yield %c : f64
  }
  return
}
