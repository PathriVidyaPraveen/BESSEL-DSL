func.func @test_sigma_x() {
  %sx = bessel.sigma_x : !bessel.operator<complex<f64>, 2>
  return
}
