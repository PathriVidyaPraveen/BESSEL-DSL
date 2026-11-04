func.func @test_scale_left_wrong_scalar(
    %s: i32,
    %op: !bessel.operator<f64, 2>) {
  %r = bessel.scale_left %s, %op : i32, !bessel.operator<f64, 2> -> !bessel.operator<f64, 2>
  return
}
