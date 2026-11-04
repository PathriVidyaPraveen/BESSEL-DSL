func.func @bad_expectation(
    %op: !bessel.operator<f64, 1>,
    %psi: !bessel.field<complex<f64>, 1, [100]>) {
  %value = bessel.expectation %op, %psi {cell_volume = 0.1 : f64}
      : !bessel.operator<f64, 1>, !bessel.field<complex<f64>, 1, [100]> -> complex<f64>
  return
}
