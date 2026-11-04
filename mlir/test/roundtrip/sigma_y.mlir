func.func @test_sigma_y() {
  %sy = bessel.sigma_y : !bessel.operator<complex<f64>, 2>
  return
}
