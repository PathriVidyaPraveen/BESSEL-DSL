func.func @test_boundaries() {
  %psi = bessel.alloc : !bessel.field<f64, 1, [101]>

  bessel.periodic %psi : !bessel.field<f64, 1, [101]>

  bessel.dirichlet %psi {value = 0.0 : f64}
      : !bessel.field<f64, 1, [101]>

  bessel.absorbing %psi {width = 1.0 : f64, strength = 2.0 : f64}
      : !bessel.field<f64, 1, [101]>

  return
}
