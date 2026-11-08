func.func @test_evolve_potential(%psi: !bessel.field<complex<f64>, 1, [101]>,
                                 %v: !bessel.field<f64, 1, [101]>) {
  %next = bessel.evolve %psi potential(%v : !bessel.field<f64, 1, [101]>) {
    equation = "GPE",
    from = 0.0 : f64,
    to = 1.0 : f64,
    step = 0.1 : f64,
    stencil = {kinetic = -5.0e-01 : f64, hbar = 1.0 : f64, nsteps = 10 : i64,
               nonlinear = 1.5 : f64, picard_tol = 1.0e-10 : f64,
               picard_max_iter = 50 : i64}
  } : !bessel.field<complex<f64>, 1, [101]> -> !bessel.field<complex<f64>, 1, [101]>
  return
}
