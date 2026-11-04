func.func @test_potential(
    %V: !bessel.field<f64, 1, [101]>) {
  %Vop = bessel.potential %V
      : !bessel.field<f64, 1, [101]>
     -> !bessel.operator<complex<f64>, 2>
  return
}
