func.func @test_potential_arity(
    %V: !bessel.field<f64, 2, [101]>) {
  %Vop = bessel.potential %V
      : !bessel.field<f64, 2, [101]>
     -> !bessel.operator<f64, 2>
  return
}
