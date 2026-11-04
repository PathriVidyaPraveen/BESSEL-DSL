func.func @test_sigma_z() {
  %sz = bessel.sigma_z : !bessel.operator<f64, 2>
  return
}
