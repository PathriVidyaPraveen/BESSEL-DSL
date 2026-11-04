func.func @bad() {
  %f = bessel.alloc : !bessel.field<f64, 1, [10]>
  %g = bessel.pointwise (%f) : (!bessel.field<f64, 1, [10]>) -> !bessel.field<f64, 1, [20]> {
  ^bb0(%v: f64):
    bessel.yield %v : f64
  }
  return
}
