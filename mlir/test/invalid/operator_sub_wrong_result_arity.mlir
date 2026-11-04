func.func @test_wrong_result_arity(
    %a: !bessel.operator<f64, 2>,
    %b: !bessel.operator<f64, 2>) {
  %c = bessel.sub %a, %b : !bessel.operator<f64, 2>, !bessel.operator<f64, 2> -> !bessel.operator<f64, 1>
  return
}
