func.func @bad_integrate(
    %f: !bessel.field<f64, 1, [100]>) {
  %value = bessel.integrate %f {cell_volume = 0x7FF0000000000000 : f64}
      : !bessel.field<f64, 1, [100]> -> f64
  return
}
