func.func @bad() {
  %f = bessel.alloc : !bessel.field<f64, 2, [10]>
  %s = bessel.integrate %f {cell_volume = 0.1 : f64} : !bessel.field<f64, 2, [10]> -> f64
  return
}
