func.func @test_sigma_y_real() {
  %sy = bessel.sigma_y : !bessel.operator<f64, 2>
  return
}
