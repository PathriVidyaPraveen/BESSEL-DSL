func.func @test_sigma_z_complex() {
  %sz = bessel.sigma_z : !bessel.operator<complex<f64>, 2>
  return
}
