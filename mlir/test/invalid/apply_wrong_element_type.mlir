func.func @test_apply_wrong_element_type(
    %op: !bessel.operator<f64, 1>,
    %psi: !bessel.field<complex<f64>, 1, [101]>) {
  %result = bessel.apply %op, %psi
      : !bessel.operator<f64, 1>,
        !bessel.field<complex<f64>, 1, [101]>
     -> !bessel.field<complex<f64>, 1, [101]>
  return
}
