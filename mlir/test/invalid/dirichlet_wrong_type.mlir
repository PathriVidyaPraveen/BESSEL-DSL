func.func @test() {
  %psi = bessel.alloc : !bessel.field<f64, 1, [101]>
  bessel.dirichlet %psi {value = 0 : i32}
      : !bessel.field<f64, 1, [101]>
  return
}
