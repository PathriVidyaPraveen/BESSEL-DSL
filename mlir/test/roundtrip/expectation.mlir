func.func @real_expectation(
    %op: !bessel.operator<f64, 1>,
    %psi: !bessel.field<f64, 1, [101]>) {
  %value = bessel.expectation %op, %psi {cell_volume = 0.1 : f64}
      : !bessel.operator<f64, 1>, !bessel.field<f64, 1, [101]> -> f64
  return
}

func.func @complex_spinor_expectation(
    %op: !bessel.operator<complex<f64>, 2>,
    %psi: !bessel.field<complex<f64>, 2, [100]>) {
  %value = bessel.expectation %op, %psi {cell_volume = 0.01 : f64}
      : !bessel.operator<complex<f64>, 2>, !bessel.field<complex<f64>, 2, [100]> -> complex<f64>
  return
}
