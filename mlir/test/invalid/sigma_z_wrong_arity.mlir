func.func @test_sigma_z_arity() {
  %sz = bessel.sigma_z : !bessel.operator<complex<f64>, 1>
  return
}
