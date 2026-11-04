func.func @test_sigma_x_wrong_arity() {
  %sx = bessel.sigma_x : !bessel.operator<f64, 1>
  return
}
