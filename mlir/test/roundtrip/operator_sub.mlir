func.func @test_operator_sub(
    %a: !bessel.operator<complex<f64>, 2>,
    %b: !bessel.operator<complex<f64>, 2>) {
  %c = bessel.sub %a, %b : !bessel.operator<complex<f64>, 2>, !bessel.operator<complex<f64>, 2> -> !bessel.operator<complex<f64>, 2>
  return
}
