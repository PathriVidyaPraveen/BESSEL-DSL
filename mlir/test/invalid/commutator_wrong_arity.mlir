func.func @test_commutator(
    %a: !bessel.operator<f64, 1>,
    %b: !bessel.operator<f64, 2>) {
  %c = bessel.commutator %a, %b : !bessel.operator<f64, 1>, !bessel.operator<f64, 2> -> !bessel.operator<f64, 1>
  return
}
