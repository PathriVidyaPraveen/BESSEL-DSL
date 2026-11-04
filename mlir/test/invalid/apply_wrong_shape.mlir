func.func @test_apply_wrong_shape(
    %op: !bessel.operator<f64, 1>,
    %psi: !bessel.field<f64, 1, [101]>) {
  %result = bessel.apply %op, %psi
      : !bessel.operator<f64, 1>,
        !bessel.field<f64, 1, [101]>
     -> !bessel.field<f64, 1, [51]>
  return
}
