func.func @test_matrix() {
  %U = bessel.matrix {re = array<f64: 0.0, 0.0, 0.0, 0.0>, im = array<f64: 0.0, -1.0, 1.0, 0.0>} : !bessel.operator<complex<f64>, 2>
  %M = bessel.matrix {re = array<f64: 1.0, 2.0, 2.0, -1.0>, im = array<f64: 0.0, 0.0, 0.0, 0.0>} : !bessel.operator<f64, 2>
  return
}