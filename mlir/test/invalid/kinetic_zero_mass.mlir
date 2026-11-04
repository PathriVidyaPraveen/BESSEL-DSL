func.func @test_kinetic_zero_mass() {
  %mass = arith.constant 0.0 : f64
  %T = bessel.kinetic %mass : f64 -> !bessel.operator<f64, 1>
  return
}
