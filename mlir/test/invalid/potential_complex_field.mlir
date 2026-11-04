func.func @test_potential_complex(
    %V: !bessel.field<complex<f64>, 1, [101]>) {
  %Vop = bessel.potential %V
      : !bessel.field<complex<f64>, 1, [101]>
     -> !bessel.operator<f64, 1>
  return
}
