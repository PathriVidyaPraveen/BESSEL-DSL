func.func @test_operator_add(
    %a: !bessel.operator<f64, 2>,
    %b: !bessel.operator<f64, 2>) {
  %c = bessel.add %a, %b : !bessel.operator<f64, 2>, !bessel.operator<f64, 2> -> !bessel.operator<f64, 2>
  return
}
