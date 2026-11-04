func.func @test_scale_right_wrong_result(
    %op: !bessel.operator<f64, 2>,
    %s: complex<f64>) {
  %r = bessel.scale_right %op, %s : !bessel.operator<f64, 2>, complex<f64> -> !bessel.operator<f64, 2>
  return
}
