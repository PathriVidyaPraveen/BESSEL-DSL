func.func @test_wrong_arity(
    %a: !bessel.operator<f64, 2>,
    %b: !bessel.operator<f64, 1>) {
  %c = bessel.add %a, %b : !bessel.operator<f64, 2>, !bessel.operator<f64, 1> -> !bessel.operator<f64, 2>
  return
}
