func.func @test_compose(
    %a: !bessel.operator<f64, 2>,
    %b: !bessel.operator<f64, 2>) {
  %c = bessel.compose %a, %b : !bessel.operator<f64, 2>, !bessel.operator<f64, 2> -> !bessel.operator<f64, 2>
  return
}
