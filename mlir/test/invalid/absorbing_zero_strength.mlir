func.func @test() {
  %psi = bessel.alloc : !bessel.field<f64, 1, [101]>
  bessel.absorbing %psi {width = 1.0 : f64, strength = 0.0 : f64}
      : !bessel.field<f64, 1, [101]>
  return
}
