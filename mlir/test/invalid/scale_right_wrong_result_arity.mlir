func.func @test_scale_right_wrong_arity(
    %op: !bessel.operator<f64, 2>,
    %s: f64) {
  %r = bessel.scale_right %op, %s : !bessel.operator<f64, 2>, f64 -> !bessel.operator<f64, 1>
  return
}
