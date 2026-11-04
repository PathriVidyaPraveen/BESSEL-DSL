func.func @test_scale_right(
    %op: !bessel.operator<complex<f64>, 2>,
    %s: f64) {
  %r = bessel.scale_right %op, %s : !bessel.operator<complex<f64>, 2>, f64 -> !bessel.operator<complex<f64>, 2>
  return
}
