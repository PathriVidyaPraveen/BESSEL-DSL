func.func @test_wrong_element_type(
    %a: !bessel.operator<f64, 2>,
    %b: !bessel.operator<complex<f64>, 2>) {
  %c = bessel.add %a, %b : !bessel.operator<f64, 2>, !bessel.operator<complex<f64>, 2> -> !bessel.operator<f64, 2>
  return
}
