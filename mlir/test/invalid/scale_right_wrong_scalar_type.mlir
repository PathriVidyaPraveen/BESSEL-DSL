func.func @test_scale_right_wrong_scalar(
    %op: !bessel.operator<f64, 2>,
    %s: i32) {
  %r = bessel.scale_right %op, %s : !bessel.operator<f64, 2>, i32 -> !bessel.operator<f64, 2>
  return
}
