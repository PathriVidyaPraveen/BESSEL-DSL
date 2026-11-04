func.func @test_kinetic_negative_mass() {
  %mass = arith.constant -1.0 : f64
  %T = bessel.kinetic %mass : f64 -> !bessel.operator<f64, 1>
  return
}
