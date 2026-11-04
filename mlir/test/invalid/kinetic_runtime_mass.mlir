func.func @test_kinetic_runtime_mass(%mass: f64) {
  %T = bessel.kinetic %mass : f64 -> !bessel.operator<f64, 1>
  return
}
