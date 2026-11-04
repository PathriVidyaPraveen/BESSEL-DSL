func.func @test_sigma_y_arity() {
  %sy = bessel.sigma_y : !bessel.operator<complex<f64>, 1>
  return
}
