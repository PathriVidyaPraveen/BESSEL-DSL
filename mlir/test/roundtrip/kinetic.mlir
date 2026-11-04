func.func @test_kinetic() {
  %mass = arith.constant 1.0 : f64
  %T = bessel.kinetic %mass : f64 -> !bessel.operator<complex<f64>, 2>
  return
}
