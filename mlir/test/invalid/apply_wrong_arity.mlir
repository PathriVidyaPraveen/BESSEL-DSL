func.func @test_apply_wrong_arity(
    %op: !bessel.operator<f64, 2>,
    %psi: !bessel.field<f64, 1, [101]>) {
  %result = bessel.apply %op, %psi
      : !bessel.operator<f64, 2>,
        !bessel.field<f64, 1, [101]>
     -> !bessel.field<f64, 1, [101]>
  return
}
